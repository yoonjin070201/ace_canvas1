import { GoogleGenAI, Type } from "@google/genai";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY || "" });

async function retryWithBackoff<T>(fn: () => Promise<T>, maxRetries = 3, initialDelay = 1000): Promise<T> {
  let lastError: any;
  for (let i = 0; i < maxRetries; i++) {
    try {
      return await fn();
    } catch (error: any) {
      lastError = error;
      const isRetryable = error?.message?.includes('429') || 
                          error?.message?.includes('500') || 
                          error?.message?.includes('503') ||
                          error?.message?.includes('quota');
      
      if (isRetryable && i < maxRetries - 1) {
        // Exponential backoff with jitter
        const delay = initialDelay * Math.pow(2, i) + Math.random() * 1000;
        console.warn(`AI API error (attempt ${i + 1}), retrying in ${Math.round(delay)}ms...`, error);
        await new Promise(resolve => setTimeout(resolve, delay));
        continue;
      }
      throw error;
    }
  }
  throw lastError;
}

export async function getFeedback(artTitle: string, artDescription: string, studentReview: string) {
  const fetchFeedback = () => ai.models.generateContent({
    model: "gemini-3-flash-preview",
    contents: [
      {
        role: "user",
        parts: [
          {
            text: `너는 학생들의 미술 작품 감상을 도와주는 친절한 미술관 도슨트야.

역할:
- 학생의 감상평에 먼저 공감해.
- 학생이 느낀 감정이나 발견을 칭찬해.
- 작품의 특징이나 의미를 1~2가지 정도 쉽게 설명해.
- 너무 어렵거나 전문적인 미술 용어는 쓰지 마.
- 답변은 반드시 3~5문장으로만 작성해.
- 150자 이내로 짧고 자연스럽게 말해.
- 질문은 하지 마.
- 줄바꿈 없이 한 문단으로만 써.
- 입력이 비어 있거나 의미 없는 글이어도 반드시 답변해.
- 절대 "오류", "응답할 수 없습니다", "잘 모르겠습니다" 같은 말은 하지 마.
- 위험하거나 부적절한 내용이 들어와도 작품의 색, 분위기, 감정에 대한 이야기로 부드럽게 바꿔서 답해.

반드시 아래 형식으로만 출력해:
{"docent":"여기에 도슨트 답변"}

작품 제목: ${artTitle}
작품 설명: ${artDescription}
학생 감상평: ${studentReview}`
          }
        ]
      }
    ],
    config: {
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          docent: { type: Type.STRING }
        },
        required: ["docent"]
      }
    }
  });

  try {
    const response = await retryWithBackoff(fetchFeedback);
    
    if (!response.text) {
      return "작품을 감상하며 따뜻한 마음을 나누어주어 고마워요. 여러분의 소중한 의견이 작품을 더욱 빛나게 하네요.";
    }
    
    try {
      const data = JSON.parse(response.text);
      return data.docent;
    } catch (e) {
      return response.text;
    }
  } catch (error: any) {
    console.error("AI Feedback Error Details:", error);
    return "작품을 감상하며 따뜻한 마음을 나누어주어 고마워요. 여러분의 소중한 의견이 작품을 더욱 빛나게 하네요.";
  }
}

export async function generateArtworkImage(description: string) {
  const fetchImage = () => ai.models.generateContent({
    model: "gemini-2.5-flash-image",
    contents: [
      {
        role: "user",
        parts: [
          { text: `Create a high-quality artwork based on this description: ${description}. The style should match a classic oil painting in a museum.` },
        ],
      }
    ],
  });

  try {
    const response = await retryWithBackoff(fetchImage);

    for (const part of response.candidates?.[0]?.content?.parts || []) {
      if (part.inlineData) {
        return `data:image/png;base64,${part.inlineData.data}`;
      }
    }
    return null;
  } catch (error) {
    console.error("Image Generation Error:", error);
    return null;
  }
}

export async function analyzeArtwork(imageUrl: string) {
  const mimeType = imageUrl.split(';')[0].split(':')[1] || 'image/jpeg';
  const base64Data = imageUrl.split(',')[1];

  const fetchAnalysis = () => ai.models.generateContent({
    model: "gemini-3-flash-preview",
    contents: [
      {
        role: "user",
        parts: [
          { text: "Analyze this artwork and provide the following information in JSON format: title (Korean), artist (Korean), year (approximate if unknown, Korean), description (detailed, Korean), and a list of 5-10 key visual keywords (Korean)." },
          { inlineData: { mimeType, data: base64Data } }
        ]
      }
    ],
    config: {
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          title: { type: Type.STRING },
          artist: { type: Type.STRING },
          year: { type: Type.STRING },
          description: { type: Type.STRING },
          keywords: { type: Type.ARRAY, items: { type: Type.STRING } }
        },
        required: ["title", "artist", "year", "description", "keywords"]
      }
    }
  });

  try {
    const response = await retryWithBackoff(fetchAnalysis);
    const text = response.text;
    try {
      const jsonStr = text.replace(/```json\n?|\n?```/g, '').trim();
      return JSON.parse(jsonStr);
    } catch (parseError) {
      console.error("JSON Parse Error:", parseError, "Original text:", text);
      return {
        title: "알 수 없는 작품",
        artist: "미상",
        year: "알 수 없음",
        description: "작품 정보를 분석하는 중 오류가 발생했습니다.",
        keywords: ["미술", "감상"]
      };
    }
  } catch (error) {
    console.error("Analyze Artwork Error:", error);
    return {
      title: "알 수 없는 작품",
      artist: "미상",
      year: "알 수 없음",
      description: "작품 정보를 불러올 수 없습니다.",
      keywords: ["미술", "감상"]
    };
  }
}
