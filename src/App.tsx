import { useCallback, useEffect, useMemo, useState } from "react";
import {
  FileCode2,
  FolderTree,
  Image as ImageIcon,
  Layers,
  RefreshCw,
  Search,
  Terminal,
} from "lucide-react";
import { CadConceptPreview } from "./components/CadConceptPreview";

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

interface WorkspacePayload {
  modules: ModuleEntry[];
  recipes: RecipeSummary[];
  captures: CaptureEntry[];
}

interface RecipeDetail {
  fileName: string;
  content: {
    name?: string;
    features?: Array<Record<string, unknown>>;
    [key: string]: unknown;
  };
}

interface ModuleDetail {
  relativePath: string;
  lineCount: number;
  preview: string;
}

type SectionTab = "concept" | "modules" | "recipes" | "captures";

export default function App() {
  const [workspace, setWorkspace] = useState<WorkspacePayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<SectionTab>("concept");
  const [categoryFilter, setCategoryFilter] = useState<string>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedModulePath, setSelectedModulePath] = useState<string | null>(null);
  const [moduleDetail, setModuleDetail] = useState<ModuleDetail | null>(null);
  const [selectedRecipeName, setSelectedRecipeName] = useState<string | null>(null);
  const [recipeDetail, setRecipeDetail] = useState<RecipeDetail | null>(null);
  const [selectedCapture, setSelectedCapture] = useState<CaptureEntry | null>(null);

  const loadWorkspace = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await fetch("/api/workspace");
      if (!response.ok) {
        throw new Error(`Workspace request failed (${response.status})`);
      }
      const data = (await response.json()) as WorkspacePayload;
      setWorkspace(data);
      if (data.modules.length > 0) {
        setSelectedModulePath((current) => current ?? data.modules[0].relativePath);
      }
      if (data.recipes.length > 0) {
        setSelectedRecipeName((current) => current ?? data.recipes[0].fileName);
      }
      if (data.captures.length > 0) {
        setSelectedCapture((current) => current ?? data.captures[0]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load workspace.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadWorkspace();
  }, [loadWorkspace]);

  useEffect(() => {
    if (!selectedModulePath) return;
    let cancelled = false;
    void fetch(`/api/modules?path=${encodeURIComponent(selectedModulePath)}`)
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error("Module load failed"))))
      .then((data: ModuleDetail) => {
        if (!cancelled) setModuleDetail(data);
      })
      .catch(() => {
        if (!cancelled) setModuleDetail(null);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedModulePath]);

  useEffect(() => {
    if (!selectedRecipeName) return;
    let cancelled = false;
    void fetch(`/api/examples/${encodeURIComponent(selectedRecipeName)}`)
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error("Recipe load failed"))))
      .then((data: RecipeDetail) => {
        if (!cancelled) setRecipeDetail(data);
      })
      .catch(() => {
        if (!cancelled) setRecipeDetail(null);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedRecipeName]);

  const categories = useMemo(() => {
    if (!workspace) return ["all"];
    return ["all", ...Array.from(new Set(workspace.modules.map((m) => m.category)))];
  }, [workspace]);

  const filteredModules = useMemo(() => {
    if (!workspace) return [];
    const q = searchQuery.trim().toLowerCase();
    return workspace.modules.filter((item) => {
      if (categoryFilter !== "all" && item.category !== categoryFilter) return false;
      if (!q) return true;
      return (
        item.name.toLowerCase().includes(q) ||
        item.relativePath.toLowerCase().includes(q)
      );
    });
  }, [workspace, categoryFilter, searchQuery]);

  const filteredRecipes = useMemo(() => {
    if (!workspace) return [];
    const q = searchQuery.trim().toLowerCase();
    return workspace.recipes.filter(
      (item) =>
        !q ||
        item.fileName.toLowerCase().includes(q) ||
        item.partName.toLowerCase().includes(q)
    );
  }, [workspace, searchQuery]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <header className="bg-white border-b border-slate-200 px-6 py-3.5 flex items-center justify-between gap-8">
        <a
          href="/"
          className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
        >
          ALIA Workspace
        </a>

        <nav className="flex items-center gap-6 text-sm font-medium text-slate-600">
          <button
            type="button"
            onClick={() => setActiveTab("concept")}
            className={`whitespace-nowrap shrink-0 pb-0.5 transition-colors ${
              activeTab === "concept"
                ? "text-slate-900 border-b-2 border-blue-600"
                : "hover:text-slate-900"
            }`}
          >
            UI Concept
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("modules")}
            className={`whitespace-nowrap shrink-0 pb-0.5 transition-colors ${
              activeTab === "modules"
                ? "text-slate-900 border-b-2 border-blue-600"
                : "hover:text-slate-900"
            }`}
          >
            Modules
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("recipes")}
            className={`whitespace-nowrap shrink-0 pb-0.5 transition-colors ${
              activeTab === "recipes"
                ? "text-slate-900 border-b-2 border-blue-600"
                : "hover:text-slate-900"
            }`}
          >
            Part Recipes
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("captures")}
            className={`whitespace-nowrap shrink-0 pb-0.5 transition-colors ${
              activeTab === "captures"
                ? "text-slate-900 border-b-2 border-blue-600"
                : "hover:text-slate-900"
            }`}
          >
            Drawing Captures
          </button>
        </nav>

        <button
          type="button"
          onClick={() => void loadWorkspace()}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          <span>Refresh</span>
        </button>
      </header>

      <div className="flex-1 max-w-[1440px] w-full mx-auto px-6 py-6 flex flex-col gap-6">
        {activeTab !== "concept" && (
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h1 className="text-xl font-semibold text-slate-900 text-balance">
                Part Builder &amp; Drawing Analysis Repository
              </h1>
              <p className="text-sm text-slate-600 mt-1">
                {workspace ? (
                  <span className="tabular-nums">
                    {workspace.modules.length} Python modules · {workspace.recipes.length} JSON recipes ·{" "}
                    {workspace.captures.length} drawing captures
                  </span>
                ) : (
                  "Inspecting sw_part_builder repository contents"
                )}
              </p>
            </div>

            <div className="relative w-full sm:w-72">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="search"
                value={searchQuery}
                onChange={(event) => setSearchQuery(event.target.value)}
                placeholder="Filter files or recipes..."
                className="w-full pl-9 pr-3 py-2 text-sm bg-white border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
              />
            </div>
          </div>
        )}

        {error && (
          <div className="bg-white border border-red-200 rounded-md px-4 py-3 text-sm text-red-700">
            {error}
          </div>
        )}

        {activeTab === "concept" && <CadConceptPreview />}

        {activeTab === "modules" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <section className="lg:col-span-5 bg-white border border-slate-200 rounded-md overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between gap-3">
                <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                  <FolderTree className="w-4 h-4 text-slate-500" />
                  <span>Source Modules</span>
                </div>
                <div className="flex items-center gap-1 p-0.5 bg-slate-100 rounded-md overflow-x-auto">
                  {categories.map((cat) => (
                    <button
                      key={cat}
                      type="button"
                      onClick={() => setCategoryFilter(cat)}
                      className={`px-2.5 py-1 text-xs font-medium rounded whitespace-nowrap shrink-0 transition-colors ${
                        categoryFilter === cat
                          ? "bg-white text-slate-900 shadow-xs"
                          : "text-slate-600 hover:text-slate-900"
                      }`}
                    >
                      {cat}
                    </button>
                  ))}
                </div>
              </div>

              {loading && !workspace ? (
                <div className="p-6 text-sm text-slate-500">Loading modules...</div>
              ) : filteredModules.length === 0 ? (
                <div className="p-6 text-sm text-slate-500">
                  No Python modules match the current filter.
                </div>
              ) : (
                <ul className="divide-y divide-slate-100 max-h-[580px] overflow-y-auto">
                  {filteredModules.map((mod) => {
                    const active = mod.relativePath === selectedModulePath;
                    return (
                      <li key={mod.relativePath}>
                        <button
                          type="button"
                          onClick={() => setSelectedModulePath(mod.relativePath)}
                          className={`w-full text-left px-4 py-2.5 flex items-center justify-between gap-4 transition-colors ${
                            active ? "bg-blue-50/70" : "hover:bg-slate-50"
                          }`}
                        >
                          <div className="min-w-0">
                            <div className="text-sm font-medium text-slate-900 truncate">
                              {mod.name}
                            </div>
                            <div className="text-xs text-slate-500 font-mono truncate">
                              {mod.relativePath}
                            </div>
                          </div>
                          <div className="text-xs text-slate-500 tabular-nums whitespace-nowrap shrink-0">
                            {mod.lineCount} lines
                          </div>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
            </section>

            <section className="lg:col-span-7 bg-white border border-slate-200 rounded-md overflow-hidden flex flex-col">
              <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between gap-4">
                <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 min-w-0">
                  <FileCode2 className="w-4 h-4 text-slate-500 shrink-0" />
                  <span className="truncate font-mono text-xs">
                    {moduleDetail?.relativePath ?? "Select a module"}
                  </span>
                </div>
                {moduleDetail && (
                  <span className="text-xs text-slate-500 tabular-nums whitespace-nowrap shrink-0">
                    {moduleDetail.lineCount} total lines
                  </span>
                )}
              </div>

              <pre className="p-4 text-xs leading-relaxed font-mono text-slate-800 bg-slate-50/50 overflow-auto max-h-[520px]">
                {moduleDetail ? moduleDetail.preview : "Select a module to inspect its source."}
              </pre>

              <div className="px-4 py-3 border-t border-slate-200 bg-white flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
                <span className="inline-flex items-center gap-1.5 font-mono">
                  <Terminal className="w-3.5 h-3.5 text-slate-400" />
                  python main.py
                </span>
                <span className="font-mono text-slate-500">
                  ..\.venv\Scripts\python.exe -m pytest -q
                </span>
              </div>
            </section>
          </div>
        )}

        {activeTab === "recipes" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <section className="lg:col-span-4 bg-white border border-slate-200 rounded-md overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex items-center gap-2 text-sm font-semibold text-slate-900">
                <Layers className="w-4 h-4 text-slate-500" />
                <span>Example JSON Recipes</span>
              </div>

              {filteredRecipes.length === 0 ? (
                <div className="p-6 text-sm text-slate-500">No recipes found.</div>
              ) : (
                <ul className="divide-y divide-slate-100">
                  {filteredRecipes.map((recipe) => {
                    const active = recipe.fileName === selectedRecipeName;
                    return (
                      <li key={recipe.fileName}>
                        <button
                          type="button"
                          onClick={() => setSelectedRecipeName(recipe.fileName)}
                          className={`w-full text-left px-4 py-3 transition-colors ${
                            active ? "bg-blue-50/70" : "hover:bg-slate-50"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-sm font-medium text-slate-900">
                              {recipe.partName}
                            </span>
                            <span className="text-xs text-slate-500 tabular-nums">
                              {recipe.featureCount} features
                            </span>
                          </div>
                          <div className="text-xs text-slate-500 mt-0.5 truncate">
                            {recipe.fileName} · {recipe.featureTypes.join(", ") || "none"}
                          </div>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
            </section>

            <section className="lg:col-span-8 bg-white border border-slate-200 rounded-md overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
                <span className="text-sm font-semibold text-slate-900">
                  {recipeDetail?.content.name ?? "Recipe Details"}
                </span>
                <span className="text-xs font-mono text-slate-500">
                  {recipeDetail?.fileName ?? ""}
                </span>
              </div>
              <pre className="p-4 text-xs leading-relaxed font-mono text-slate-800 bg-slate-50/50 overflow-auto max-h-[560px]">
                {recipeDetail
                  ? JSON.stringify(recipeDetail.content, null, 2)
                  : "Select an example recipe."}
              </pre>
            </section>
          </div>
        )}

        {activeTab === "captures" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <section className="lg:col-span-4 bg-white border border-slate-200 rounded-md overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex items-center gap-2 text-sm font-semibold text-slate-900">
                <ImageIcon className="w-4 h-4 text-slate-500" />
                <span>Saved Captures</span>
              </div>

              {!workspace || workspace.captures.length === 0 ? (
                <div className="p-6 text-sm text-slate-500">
                  No captured screenshots found in public/assets/aistudio.
                </div>
              ) : (
                <ul className="divide-y divide-slate-100 max-h-[580px] overflow-y-auto">
                  {workspace.captures.map((cap) => {
                    const active = selectedCapture?.fileName === cap.fileName;
                    return (
                      <li key={cap.fileName}>
                        <button
                          type="button"
                          onClick={() => setSelectedCapture(cap)}
                          className={`w-full text-left px-4 py-2.5 flex items-center justify-between gap-3 transition-colors ${
                            active ? "bg-blue-50/70" : "hover:bg-slate-50"
                          }`}
                        >
                          <span className="text-xs font-mono text-slate-900 truncate">
                            {cap.fileName}
                          </span>
                          <span className="text-xs text-slate-500 tabular-nums shrink-0">
                            {Math.round(cap.sizeBytes / 1024)} KB
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
            </section>

            <section className="lg:col-span-8 bg-white border border-slate-200 rounded-md overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
                <span className="text-sm font-semibold text-slate-900 font-mono">
                  {selectedCapture?.fileName ?? "Capture Preview"}
                </span>
                {selectedCapture && (
                  <span className="text-xs text-slate-500 tabular-nums">
                    {Math.round(selectedCapture.sizeBytes / 1024)} KB
                  </span>
                )}
              </div>
              <div className="p-4 bg-slate-100 min-h-[360px] flex items-center justify-center">
                {selectedCapture ? (
                  <img
                    src={selectedCapture.url}
                    alt={selectedCapture.fileName}
                    referrerPolicy="no-referrer"
                    className="max-w-full max-h-[520px] object-contain border border-slate-200 bg-white"
                  />
                ) : (
                  <span className="text-sm text-slate-500">
                    Select a drawing capture to preview.
                  </span>
                )}
              </div>
            </section>
          </div>
        )}
      </div>
    </div>
  );
}
