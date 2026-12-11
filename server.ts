import fs from "node:fs/promises";
import path from "node:path";
import express from "express";
import type { Request, Response } from "express";

const ROOT_DIR = process.cwd();
const PART_BUILDER_DIR = path.join(ROOT_DIR, "sw_part_builder");
const EXAMPLES_DIR = path.join(PART_BUILDER_DIR, "examples");
const CAPTURES_DIR = path.join(ROOT_DIR, "public", "assets", "aistudio");
const PORT = Number(process.env.PORT) || 3000;

interface ModuleEntry {
  name: string;
  category: string;
  relativePath: string;
  sizeBytes: number;
  lineCount: number;
}

interface RecipeSummary {
  fileName: string;
  partName: string;
  featureCount: number;
  featureTypes: string[];
}

interface CaptureEntry {
  fileName: string;
  url: string;
  sizeBytes: number;
  modifiedAt: string;
}

async function listPythonModules(): Promise<ModuleEntry[]> {
  const categories = [
    { category: "core", dir: path.join(PART_BUILDER_DIR, "partbuilder", "core") },
    { category: "services", dir: path.join(PART_BUILDER_DIR, "partbuilder", "services") },
    { category: "backends", dir: path.join(PART_BUILDER_DIR, "partbuilder", "backends") },
    { category: "ui", dir: path.join(PART_BUILDER_DIR, "partbuilder", "ui") },
    { category: "tests", dir: path.join(PART_BUILDER_DIR, "tests") },
  ];

  const entries: ModuleEntry[] = [];
  for (const group of categories) {
    try {
      const files = await fs.readdir(group.dir);
      for (const file of files.sort()) {
        if (!file.endsWith(".py") || file === "__init__.py") continue;
        const fullPath = path.join(group.dir, file);
        const stat = await fs.stat(fullPath);
        if (!stat.isFile()) continue;
        const content = await fs.readFile(fullPath, "utf8");
        entries.push({
          name: file,
          category: group.category,
          relativePath: path.relative(PART_BUILDER_DIR, fullPath),
          sizeBytes: stat.size,
          lineCount: content.split("\n").length,
        });
      }
    } catch {
      // Directory absent
    }
  }
  return entries;
}

async function listRecipes(): Promise<RecipeSummary[]> {
  try {
    const files = await fs.readdir(EXAMPLES_DIR);
    const recipes: RecipeSummary[] = [];
    for (const file of files.sort()) {
      if (!file.endsWith(".json")) continue;
      const fullPath = path.join(EXAMPLES_DIR, file);
      const raw = await fs.readFile(fullPath, "utf8");
      const parsed = JSON.parse(raw) as {
        name?: unknown;
        features?: Array<{ type?: unknown }>;
      };
      const features = Array.isArray(parsed.features) ? parsed.features : [];
      recipes.push({
        fileName: file,
        partName: typeof parsed.name === "string" ? parsed.name : file,
        featureCount: features.length,
        featureTypes: Array.from(
          new Set(
            features
              .map((item) => (typeof item.type === "string" ? item.type : "unknown"))
              .filter(Boolean)
          )
        ),
      });
    }
    return recipes;
  } catch {
    return [];
  }
}

async function listCaptures(): Promise<CaptureEntry[]> {
  try {
    const files = await fs.readdir(CAPTURES_DIR);
    const items: CaptureEntry[] = [];
    for (const file of files.sort()) {
      if (!/\.(png|jpg|jpeg)$/i.test(file)) continue;
      const fullPath = path.join(CAPTURES_DIR, file);
      const stat = await fs.stat(fullPath);
      if (!stat.isFile()) continue;
      items.push({
        fileName: file,
        url: `/assets/aistudio/${encodeURIComponent(file)}`,
        sizeBytes: stat.size,
        modifiedAt: stat.mtime.toISOString(),
      });
    }
    return items.reverse();
  } catch {
    return [];
  }
}

async function startServer() {
  const app = express();
  app.use(express.json());

  app.get("/api/health", (_req: Request, res: Response) => {
    res.json({ ok: true });
  });

  app.get("/api/workspace", async (_req: Request, res: Response) => {
    try {
      const [modules, recipes, captures] = await Promise.all([
        listPythonModules(),
        listRecipes(),
        listCaptures(),
      ]);
      res.json({
        modules,
        recipes,
        captures,
      });
    } catch (error) {
      res.status(500).json({
        error: error instanceof Error ? error.message : "Failed to inspect workspace.",
      });
    }
  });

  app.get("/api/examples/:fileName", async (req: Request, res: Response) => {
    const safeName = path.basename(String(req.params.fileName || ""));
    if (!safeName.endsWith(".json")) {
      res.status(400).json({ error: "Recipe file must be JSON." });
      return;
    }
    try {
      const target = path.join(EXAMPLES_DIR, safeName);
      const raw = await fs.readFile(target, "utf8");
      res.json({ fileName: safeName, content: JSON.parse(raw) });
    } catch {
      res.status(404).json({ error: "Recipe file not found." });
    }
  });

  app.get("/api/modules", async (req: Request, res: Response) => {
    const requested = typeof req.query.path === "string" ? req.query.path : "";
    const resolved = path.resolve(PART_BUILDER_DIR, requested);
    const allowedPrefix = path.resolve(PART_BUILDER_DIR) + path.sep;
    if (!resolved.startsWith(allowedPrefix) || !resolved.endsWith(".py")) {
      res.status(400).json({ error: "Invalid module path." });
      return;
    }
    try {
      const content = await fs.readFile(resolved, "utf8");
      const lines = content.split("\n");
      res.json({
        relativePath: path.relative(PART_BUILDER_DIR, resolved),
        lineCount: lines.length,
        preview: lines.slice(0, 120).join("\n"),
      });
    } catch {
      res.status(404).json({ error: "Module file not found." });
    }
  });

  if (process.env.NODE_ENV === "production") {
    const distDir = path.join(ROOT_DIR, "dist");
    app.use(express.static(distDir));
    app.use(express.static(path.join(ROOT_DIR, "public")));
    app.get("*all", (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  } else {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
