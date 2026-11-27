import "dotenv/config";
import express from "express";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI, ThinkingLevel, Type } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;

interface CurateRequestBody {
  genre?: string;
  mood?: string;
  language?: string;
  era?: string;
  twist?: string;
}

const SYSTEM_INSTRUCTION = `You are CineMatch AI, an expert, spoiler-free film curator and cinema historian.
Your job is to recommend exactly 4 real, verified feature films that accurately match the user's preferences.

Strict curation rules:
1. Only recommend real, verified movies that genuinely exist. Never invent movie titles, years, or runtimes.
2. Strictly enforce the requested Genre, Mood/Vibe, Language/Cinema Industry, Era/Release Window, and any Optional Extra Twist.
3. Zero spoilers: Every "hook" must be exactly 2 crisp, engaging sentences describing only the opening premise, setting, and atmosphere—NEVER reveal plot twists, third-act turns, or endings.
4. "whyItFits" must be exactly 1 concise sentence connecting the film's tone, pacing, or craft directly to the user's selected mood and optional extra twist (without spoiling).
5. "matchScore" must be an honest integer between 84 and 99 reflecting how closely the film aligns with every criterion. Vary the scores naturally across the 4 picks.
6. "runtime" must be formatted cleanly like "2h 28m" or "1h 44m".
7. "whereToWatch" should be a helpful general availability hint, such as "Typically available on Netflix / Prime Video — check local availability" or "Typically available on Criterion Channel / Apple TV — check local availability".
8. Ensure all 4 recommendations are distinct from one another and offer compelling variety within the user's constraints.`;

const MOVIE_RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    movies: {
      type: Type.ARRAY,
      description: "Exactly 4 real, verified movie recommendations matching the criteria.",
      items: {
        type: Type.OBJECT,
        properties: {
          title: {
            type: Type.STRING,
            description: "The official English or commonly known theatrical title of the film.",
          },
          year: {
            type: Type.INTEGER,
            description: "The four-digit theatrical release year.",
          },
          genre: {
            type: Type.STRING,
            description: "Primary genre label (e.g., Sci-Fi, Thriller, Drama).",
          },
          runtime: {
            type: Type.STRING,
            description: "Formatted runtime such as '2h 28m' or '1h 52m'.",
          },
          matchScore: {
            type: Type.INTEGER,
            description: "Integer percentage between 84 and 99 representing vibe match.",
          },
          hook: {
            type: Type.STRING,
            description: "Exactly 2 crisp, spoiler-free sentences describing the film's premise.",
          },
          whyItFits: {
            type: Type.STRING,
            description: "Exactly 1 sentence explaining why this film fits the selected mood and extra twist.",
          },
          whereToWatch: {
            type: Type.STRING,
            description: "General streaming availability hint ending with '— check local availability'.",
          },
        },
        required: [
          "title",
          "year",
          "genre",
          "runtime",
          "matchScore",
          "hook",
          "whyItFits",
          "whereToWatch",
        ],
      },
    },
  },
  required: ["movies"],
};

function sanitizeField(value: unknown, fallback: string, maxLength = 120): string {
  if (typeof value !== "string") return fallback;
  const trimmed = value.trim().slice(0, maxLength);
  return trimmed.length > 0 ? trimmed : fallback;
}

async function callCuratorModel(
  ai: GoogleGenAI,
  model: string,
  prompt: string,
  useLowThinking: boolean
): Promise<string> {
  const response = await ai.models.generateContent({
    model,
    contents: prompt,
    config: {
      systemInstruction: SYSTEM_INSTRUCTION,
      responseMimeType: "application/json",
      responseSchema: MOVIE_RESPONSE_SCHEMA,
      ...(useLowThinking
        ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } }
        : {}),
    },
  });
  if (!response.text) {
    throw new Error("Empty response received from Gemini API.");
  }
  return response.text;
}

async function generateWithRetry(
  ai: GoogleGenAI,
  prompt: string,
  retries = 1
): Promise<string> {
  let lastError: unknown;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      return await callCuratorModel(ai, "gemini-4-hydrogen", prompt, true);
    } catch (error) {
      lastError = error;
      const message = error instanceof Error ? error.message : String(error);
      const isTransient =
        message.includes("503") ||
        message.includes("500") ||
        message.includes("429") ||
        message.toLowerCase().includes("unavailable");
      if (!isTransient) {
        throw error;
      }
      if (attempt < retries) {
        await new Promise((resolve) => setTimeout(resolve, 600 * Math.pow(2, attempt)));
      }
    }
  }

  // Fallback to gemini-3.1-flash-lite if primary model has a transient high-demand spike
  try {
    return await callCuratorModel(ai, "gemini-3.1-flash-lite", prompt, false);
  } catch {
    throw lastError;
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "16kb" }));

  app.post("/api/curate", async (req, res) => {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      res.status(500).json({
        error: "Gemini API key is not configured on the server. Check Settings > Secrets.",
      });
      return;
    }

    const body = (req.body ?? {}) as CurateRequestBody;
    const genre = sanitizeField(body.genre, "Sci-Fi", 60);
    const mood = sanitizeField(body.mood, "Mind-Bending", 60);
    const language = sanitizeField(body.language, "Any", 80);
    const era = sanitizeField(body.era, "Any Era", 80);
    const twist = typeof body.twist === "string" ? body.twist.trim().slice(0, 200) : "";

    const promptLines = [
      `Curate 4 real, verified feature films matching these exact preferences:`,
      `- Primary Genre: ${genre}`,
      `- Mood / Vibe: ${mood}`,
      `- Language / Cinema Industry: ${language}`,
      `- Era / Release Window: ${era}`,
    ];
    if (twist) {
      promptLines.push(`- Extra Viewer Twist / Constraint: "${twist}"`);
    } else {
      promptLines.push(`- Extra Viewer Twist / Constraint: None specified`);
    }
    promptLines.push(
      `Return exactly 4 distinct movies in the required JSON schema. Keep hooks strictly spoiler-free (2 sentences).`
    );

    try {
      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: {
          headers: {
            "User-Agent": "aistudio-build",
          },
        },
      });

      const rawJson = await generateWithRetry(ai, promptLines.join("\n"));
      const parsed = JSON.parse(rawJson) as { movies?: unknown[] };

      if (!parsed || !Array.isArray(parsed.movies) || parsed.movies.length === 0) {
        res.status(502).json({
          error: "Curator returned an unexpected format. Please try again.",
        });
        return;
      }

      const movies = parsed.movies.slice(0, 4);
      res.json({ movies });
    } catch (error) {
      const message = error instanceof Error ? error.message : "Failed to curate recommendations.";
      console.error("Error in /api/curate:", message);

      if (message.includes("API_KEY_INVALID") || message.includes("PERMISSION_DENIED")) {
        res.status(403).json({
          error: "API key permission error. Please verify your Gemini API key in Settings > Secrets.",
        });
        return;
      }

      if (message.includes("RESOURCE_EXHAUSTED") || message.includes("429")) {
        res.status(429).json({
          error: "Rate limit reached. Please wait a moment before curating another watchlist.",
        });
        return;
      }

      if (message.includes("503") || message.toLowerCase().includes("unavailable")) {
        res.status(503).json({
          error: "The film curator AI is experiencing temporary high demand. Please try again in a few seconds.",
        });
        return;
      }

      res.status(500).json({
        error: "Unable to curate movies right now. Please try again in a moment.",
      });
    }
  });

  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, "dist");
    app.use(express.static(distPath));
    app.get("/{*path}", (_req, res) => {
      const indexFile = path.join(distPath, "index.html");
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send("Build artifacts not found.");
      }
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`CineMatch AI server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
