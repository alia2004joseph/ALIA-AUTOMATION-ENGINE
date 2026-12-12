import { useState } from "react";
import {
  Box,
  Check,
  ChevronDown,
  ChevronRight,
  Eye,
  EyeOff,
  Layers,
  Link2,
  Ruler,
  ScanLine,
} from "lucide-react";
import cadConceptImg from "../assets/images/alia_cad_ui_1797110599740.jpg";
import cadLightConceptImg from "../assets/images/alia_cad_light_1797111269351.jpg";

type PreviewMode = "interactive" | "concept_image";
type ArtworkVersion = "light" | "dark";
type DomainMode = "part" | "weldment" | "sheet_metal";

interface TreeItem {
  id: string;
  group: "views" | "entities" | "features";
  label: string;
  roleOrType: string;
  plane: string;
  dimensionMm: string;
  evidence: string;
  notes: string;
}

const DOMAIN_ITEMS: Record<DomainMode, TreeItem[]> = {
  part: [
    {
      id: "view-front",
      group: "views",
      label: "Front View",
      roleOrType: "Orthographic Projection",
      plane: "Front (XY)",
      dimensionMm: "40.0 × 40.0 mm",
      evidence: "Matched layout & alignment",
      notes: "Primary vertical flange and 2× Ø10 mounting holes.",
    },
    {
      id: "view-top",
      group: "views",
      label: "Top View",
      roleOrType: "Orthographic Projection",
      plane: "Top (XZ)",
      dimensionMm: "40.0 × 40.0 mm",
      evidence: "Aligned vertically under Front",
      notes: "Base flange footprint and 2× Ø10 through-holes.",
    },
    {
      id: "view-right",
      group: "views",
      label: "Right View",
      roleOrType: "Orthographic Projection",
      plane: "Right (YZ)",
      dimensionMm: "40.0 × 6.0 mm wall",
      evidence: "Aligned horizontally with Front",
      notes: "Shows uniform 6.0 mm wall thickness and L-profile.",
    },
    {
      id: "ent-profile",
      group: "entities",
      label: "Outer Profile",
      roleOrType: "Closed Contour",
      plane: "Right / Front",
      dimensionMm: "40.0 × 40.0 × 6.0 mm",
      evidence: "Qwen2.5-VL + OpenCV contour snap",
      notes: "Dimension lines and centerlines stripped cleanly.",
    },
    {
      id: "ent-holes",
      group: "entities",
      label: "Mounting Holes (4×)",
      roleOrType: "Circle / Hole",
      plane: "Front & Top",
      dimensionMm: "Ø10.0 mm · Pitch 25.0 mm",
      evidence: "Linked directly to Ø10 callout",
      notes: "Calibrated px-to-mm scale: 11.42 px/mm.",
    },
    {
      id: "ent-fillet",
      group: "entities",
      label: "Corner & Bend Fillets",
      roleOrType: "Arc / Fillet",
      plane: "Front / Top / Right",
      dimensionMm: "R3.0 mm / R5.0 mm",
      evidence: "Arc fit from clean contour",
      notes: "Tangent continuity verified across endpoints.",
    },
    {
      id: "feat-sketch1",
      group: "features",
      label: "Sketch1",
      roleOrType: "SolidWorks 2D Sketch",
      plane: "Right Plane",
      dimensionMm: "40.0 × 40.0 mm L-section",
      evidence: "Fully constrained from IR",
      notes: "Ready for InsertSketch + Boss-Extrude.",
    },
    {
      id: "feat-extrude1",
      group: "features",
      label: "Boss-Extrude1",
      roleOrType: "SolidWorks Extrude",
      plane: "Mid Plane",
      dimensionMm: "Depth 40.0 mm",
      evidence: "Cross-view width verified",
      notes: "Volume matches CadQuery preview.",
    },
    {
      id: "feat-cut1",
      group: "features",
      label: "Cut-Extrude1",
      roleOrType: "SolidWorks Cut",
      plane: "Front & Top Faces",
      dimensionMm: "4× Ø10.0 mm Through All",
      evidence: "Linked hole entities",
      notes: "Coaxial hole axes validated.",
    },
  ],
  weldment: [
    {
      id: "view-front",
      group: "views",
      label: "Front Elevation",
      roleOrType: "Orthographic Projection",
      plane: "Front (XY)",
      dimensionMm: "600.0 × 450.0 mm",
      evidence: "Frame boundary detected",
      notes: "Vertical legs and top horizontal cross-rail.",
    },
    {
      id: "view-top",
      group: "views",
      label: "Top Plan",
      roleOrType: "Orthographic Projection",
      plane: "Top (XZ)",
      dimensionMm: "600.0 × 400.0 mm",
      evidence: "Aligned under Front",
      notes: "Rectangular base frame perimeter.",
    },
    {
      id: "ent-profile",
      group: "entities",
      label: "Frame Centerlines",
      roleOrType: "3D Wire Path",
      plane: "3D Sketch Space",
      dimensionMm: "8 tubular segments",
      evidence: "Synthesized from Front + Top",
      notes: "Mapped to SolidWorks Sketch3D segments.",
    },
    {
      id: "feat-extrude1",
      group: "features",
      label: "Structural Member1",
      roleOrType: "WeldmentMember (.sldlfp)",
      plane: "Sketch3D1",
      dimensionMm: "40×40×3 SHS Steel",
      evidence: "Callout matched to .sldlfp",
      notes: "Corner treatment: Miter (1), auto-trimmed.",
    },
  ],
  sheet_metal: [
    {
      id: "view-front",
      group: "views",
      label: "Flat Pattern",
      roleOrType: "Sheet Metal Layout",
      plane: "Top (XY)",
      dimensionMm: "120.0 × 80.0 mm blank",
      evidence: "Outer cut boundary + bend lines",
      notes: "Bend callout: UP 90° R2.0.",
    },
    {
      id: "view-right",
      group: "views",
      label: "Folded Side Profile",
      roleOrType: "Orthographic Projection",
      plane: "Right (YZ)",
      dimensionMm: "Thickness 2.0 mm (14 ga)",
      evidence: "Uniform wall thickness detected",
      notes: "Confirms 90° upward flange direction.",
    },
    {
      id: "ent-holes",
      group: "entities",
      label: "Flange Relief & Slots",
      roleOrType: "Sheet Cutouts",
      plane: "Flat Pattern",
      dimensionMm: "2× Ø8.0 mm · Bend R2.0",
      evidence: "Dimension-to-slot association",
      notes: "K-factor 0.44 applied for bend allowance.",
    },
    {
      id: "feat-extrude1",
      group: "features",
      label: "Base-Flange + Edge-Flange",
      roleOrType: "SolidWorks Sheet Metal",
      plane: "Top Plane",
      dimensionMm: "2.0 mm Sheet · 90° Bend",
      evidence: "Flat + folded views consistent",
      notes: "Ready for InsertSheetMetalBaseFlange2.",
    },
  ],
};

export function CadConceptPreview() {
  const [previewMode, setPreviewMode] = useState<PreviewMode>("concept_image");
  const [artworkVersion, setArtworkVersion] = useState<ArtworkVersion>("light");
  const [domainMode, setDomainMode] = useState<DomainMode>("part");
  const [selectedId, setSelectedId] = useState<string>("ent-holes");
  const [showDimensions, setShowDimensions] = useState(true);
  const [showLinks, setShowLinks] = useState(true);
  const [stripDimLines, setStripDimLines] = useState(false);
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({});

  const items = DOMAIN_ITEMS[domainMode];
  const selectedItem =
    items.find((item) => item.id === selectedId) ?? items[0];

  const handleDomainChange = (next: DomainMode) => {
    setDomainMode(next);
    const nextItems = DOMAIN_ITEMS[next];
    if (!nextItems.some((item) => item.id === selectedId)) {
      setSelectedId(nextItems[0].id);
    }
  };

  const toggleGroup = (group: string) => {
    setCollapsedGroups((prev) => ({ ...prev, [group]: !prev[group] }));
  };

  const groups: Array<{ key: TreeItem["group"]; title: string }> = [
    { key: "views", title: "Orthographic Views" },
    { key: "entities", title: "Geometry Entities" },
    { key: "features", title: "SolidWorks Features" },
  ];

  const isSelected = (id: string) => selectedItem.id === id;

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-900">
            Future PySide6 Desktop Workstation Preview
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Interactive layout and visual concept showing how drawing extraction, Qwen2.5-VL entity links, and SolidWorks 3D verification come together.
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-slate-200/80 rounded-md">
          <button
            type="button"
            onClick={() => setPreviewMode("interactive")}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
              previewMode === "interactive"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Interactive CAD Layout
          </button>
          <button
            type="button"
            onClick={() => setPreviewMode("concept_image")}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
              previewMode === "concept_image"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Concept Artwork
          </button>
        </div>
      </div>

      {previewMode === "concept_image" ? (
        <div
          className={`border rounded-lg overflow-hidden ${
            artworkVersion === "light"
              ? "bg-white border-slate-200"
              : "bg-zinc-900 border-zinc-800"
          }`}
        >
          <div
            className={`px-4 py-3 border-b flex flex-wrap items-center justify-between gap-3 text-xs ${
              artworkVersion === "light"
                ? "border-slate-200 text-slate-600"
                : "border-zinc-800 text-zinc-300"
            }`}
          >
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`font-medium ${
                  artworkVersion === "light" ? "text-slate-900" : "text-zinc-100"
                }`}
              >
                {artworkVersion === "light"
                  ? "Light Technical CAD (Sheet Metal + Weldment Assembly)"
                  : "Dark Graphite Workstation (Machined 2D-to-3D Part)"}
              </span>
              <span aria-hidden="true">·</span>
              <span>
                {artworkVersion === "light"
                  ? "SolidWorks-style ribbon · Drawing blueprint sheet · Assembly mates & calibration"
                  : "Split 2D drawing inspection · 3D parametric preview · Engineering IR checks"}
              </span>
            </div>

            <div
              className={`flex items-center gap-1 p-0.5 rounded ${
                artworkVersion === "light" ? "bg-slate-100" : "bg-zinc-800"
              }`}
            >
              <button
                type="button"
                onClick={() => setArtworkVersion("light")}
                className={`px-2.5 py-1 text-xs rounded transition-colors whitespace-nowrap ${
                  artworkVersion === "light"
                    ? "bg-white text-slate-900 font-medium shadow-xs"
                    : "text-zinc-400 hover:text-zinc-100"
                }`}
              >
                Light Technical CAD
              </button>
              <button
                type="button"
                onClick={() => setArtworkVersion("dark")}
                className={`px-2.5 py-1 text-xs rounded transition-colors whitespace-nowrap ${
                  artworkVersion === "dark"
                    ? "bg-zinc-950 text-zinc-100 font-medium"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                Dark Graphite CAD
              </button>
            </div>
          </div>
          <div
            className={`p-4 flex justify-center ${
              artworkVersion === "light" ? "bg-slate-100" : "bg-zinc-950"
            }`}
          >
            <img
              src={artworkVersion === "light" ? cadLightConceptImg : cadConceptImg}
              alt={
                artworkVersion === "light"
                  ? "Light theme SolidWorks-style PySide6 CAD desktop UI concept showing sheet metal and weldment assembly"
                  : "Dark graphite PySide6 CAD desktop UI concept showing 2D orthographic bracket and 3D preview"
              }
              referrerPolicy="no-referrer"
              className={`w-full max-w-[1280px] h-auto rounded border ${
                artworkVersion === "light" ? "border-slate-300" : "border-zinc-800"
              }`}
            />
          </div>
        </div>
      ) : (
        <div className="bg-zinc-900 text-zinc-100 border border-zinc-800 rounded-lg overflow-hidden shadow-sm">
          {/* Workstation Top Toolbar */}
          <div className="px-4 py-2.5 bg-zinc-950 border-b border-zinc-800 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <span className="text-xs font-semibold tracking-wide text-zinc-100">
                ALIA CAD Studio
              </span>
              <span className="text-zinc-600" aria-hidden="true">
                ·
              </span>
              <div className="flex items-center gap-1 bg-zinc-900 p-0.5 rounded border border-zinc-800">
                {(
                  [
                    { id: "part", label: "Machined Part" },
                    { id: "weldment", label: "Weldment" },
                    { id: "sheet_metal", label: "Sheet Metal" },
                  ] as const
                ).map((mode) => (
                  <button
                    key={mode.id}
                    type="button"
                    onClick={() => handleDomainChange(mode.id)}
                    className={`px-2.5 py-1 text-xs rounded transition-colors whitespace-nowrap ${
                      domainMode === mode.id
                        ? "bg-zinc-800 text-cyan-300 font-medium"
                        : "text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    {mode.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setShowDimensions((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs rounded border transition-colors whitespace-nowrap ${
                  showDimensions && !stripDimLines
                    ? "bg-amber-500/10 border-amber-500/40 text-amber-300"
                    : "bg-zinc-900 border-zinc-700 text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Ruler className="w-3.5 h-3.5" />
                <span>Dimensions</span>
              </button>

              <button
                type="button"
                onClick={() => setShowLinks((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs rounded border transition-colors whitespace-nowrap ${
                  showLinks && !stripDimLines
                    ? "bg-emerald-500/10 border-emerald-500/40 text-emerald-300"
                    : "bg-zinc-900 border-zinc-700 text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Link2 className="w-3.5 h-3.5" />
                <span>Entity Links</span>
              </button>

              <button
                type="button"
                onClick={() => setStripDimLines((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs rounded border transition-colors whitespace-nowrap ${
                  stripDimLines
                    ? "bg-cyan-500/15 border-cyan-400/50 text-cyan-200"
                    : "bg-zinc-900 border-zinc-700 text-zinc-300 hover:text-white"
                }`}
              >
                {stripDimLines ? (
                  <Eye className="w-3.5 h-3.5" />
                ) : (
                  <EyeOff className="w-3.5 h-3.5" />
                )}
                <span>{stripDimLines ? "Clean Sketch Geometry" : "Strip Dim Lines"}</span>
              </button>
            </div>
          </div>

          {/* Main 4-Pane Desktop CAD Workspace */}
          <div className="grid grid-cols-1 lg:grid-cols-12 min-h-[540px]">
            {/* Left Dock: Feature & Entity Tree */}
            <aside className="lg:col-span-3 bg-zinc-900/95 border-b lg:border-b-0 lg:border-r border-zinc-800 p-3 flex flex-col gap-3">
              <div className="flex items-center justify-between text-xs font-semibold text-zinc-300 px-1">
                <span className="inline-flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-cyan-400" />
                  Feature &amp; Entity Tree
                </span>
                <span className="text-zinc-500 font-normal">mm</span>
              </div>

              <div className="flex flex-col gap-2">
                {groups.map((grp) => {
                  const groupItems = items.filter((it) => it.group === grp.key);
                  if (groupItems.length === 0) return null;
                  const collapsed = Boolean(collapsedGroups[grp.key]);
                  return (
                    <div key={grp.key} className="flex flex-col">
                      <button
                        type="button"
                        onClick={() => toggleGroup(grp.key)}
                        className="flex items-center gap-1.5 px-1.5 py-1 text-xs font-medium text-zinc-400 hover:text-zinc-200 text-left"
                      >
                        {collapsed ? (
                          <ChevronRight className="w-3.5 h-3.5 shrink-0" />
                        ) : (
                          <ChevronDown className="w-3.5 h-3.5 shrink-0" />
                        )}
                        <span>{grp.title}</span>
                      </button>

                      {!collapsed && (
                        <ul className="mt-0.5 flex flex-col gap-0.5 pl-3">
                          {groupItems.map((it) => {
                            const active = isSelected(it.id);
                            return (
                              <li key={it.id}>
                                <button
                                  type="button"
                                  onClick={() => setSelectedId(it.id)}
                                  className={`w-full text-left px-2.5 py-1.5 rounded text-xs transition-colors flex items-center justify-between gap-2 ${
                                    active
                                      ? "bg-cyan-500/15 text-cyan-200 border border-cyan-500/40"
                                      : "text-zinc-300 hover:bg-zinc-800/80 border border-transparent"
                                  }`}
                                >
                                  <span className="truncate">{it.label}</span>
                                </button>
                              </li>
                            );
                          })}
                        </ul>
                      )}
                    </div>
                  );
                })}
              </div>
            </aside>

            {/* Center-Left: 2D Orthographic Canvas */}
            <section className="lg:col-span-4 bg-zinc-950 border-b lg:border-b-0 lg:border-r border-zinc-800 p-3 flex flex-col">
              <div className="flex items-center justify-between text-xs text-zinc-400 pb-2 border-b border-zinc-800/80">
                <span className="inline-flex items-center gap-1.5 text-zinc-200 font-medium">
                  <ScanLine className="w-3.5 h-3.5 text-cyan-400" />
                  2D Orthographic Sheet
                </span>
                <span className="font-mono text-[11px] text-zinc-500">
                  {stripDimLines ? "Geometry Only" : "Annotated Views"}
                </span>
              </div>

              <div className="flex-1 flex items-center justify-center py-2">
                {domainMode === "part" ? (
                  <svg
                    viewBox="0 0 360 360"
                    className="w-full max-w-[340px] h-auto select-none"
                    aria-label="2D orthographic drawing of L-bracket"
                  >
                    {/* Subtle drafting grid */}
                    <defs>
                      <pattern id="cadGrid" width="20" height="20" patternUnits="userSpaceOnUse">
                        <path
                          d="M 20 0 L 0 0 0 20"
                          fill="none"
                          stroke="#1f2937"
                          strokeWidth="0.6"
                        />
                      </pattern>
                    </defs>
                    <rect width="360" height="360" fill="url(#cadGrid)" rx="4" />

                    {/* Front View (Top-Left) */}
                    <g
                      className="cursor-pointer"
                      onClick={() => setSelectedId("view-front")}
                    >
                      <rect
                        x="36"
                        y="48"
                        width="148"
                        height="112"
                        rx="2"
                        fill="none"
                        stroke={isSelected("view-front") ? "#38bdf8" : "transparent"}
                        strokeDasharray="4 3"
                        strokeWidth="1.2"
                      />
                      {/* Outer Front L-bracket vertical flange */}
                      <path
                        d="M 52 146 L 52 72 Q 52 60 64 60 L 156 60 Q 168 60 168 72 L 168 146 Z"
                        fill="none"
                        stroke={
                          isSelected("ent-profile") || isSelected("feat-sketch1")
                            ? "#67e8f9"
                            : "#22d3ee"
                        }
                        strokeWidth={isSelected("ent-profile") ? "2.6" : "2"}
                      />
                      {/* Base flange lip */}
                      <line
                        x1="52"
                        y1="132"
                        x2="168"
                        y2="132"
                        stroke="#22d3ee"
                        strokeWidth="1.6"
                      />
                      {/* Two holes */}
                      {[82, 138].map((cx) => (
                        <g
                          key={`fh-${cx}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            setSelectedId("ent-holes");
                          }}
                        >
                          <circle
                            cx={cx}
                            cy="92"
                            r="11"
                            fill={isSelected("ent-holes") ? "rgba(34,211,238,0.16)" : "none"}
                            stroke={isSelected("ent-holes") ? "#67e8f9" : "#22d3ee"}
                            strokeWidth={isSelected("ent-holes") ? "2.5" : "1.8"}
                          />
                          {!stripDimLines && (
                            <>
                              <line x1={cx - 15} y1="92" x2={cx + 15} y2="92" stroke="#64748b" strokeDasharray="3 2" strokeWidth="0.9" />
                              <line x1={cx} y1="77" x2={cx} y2="107" stroke="#64748b" strokeDasharray="3 2" strokeWidth="0.9" />
                            </>
                          )}
                        </g>
                      ))}
                    </g>

                    {/* Top View (Bottom-Left) */}
                    <g
                      className="cursor-pointer"
                      onClick={() => setSelectedId("view-top")}
                    >
                      <rect
                        x="36"
                        y="196"
                        width="148"
                        height="112"
                        rx="2"
                        fill="none"
                        stroke={isSelected("view-top") ? "#38bdf8" : "transparent"}
                        strokeDasharray="4 3"
                        strokeWidth="1.2"
                      />
                      <path
                        d="M 52 210 L 168 210 L 168 284 Q 168 296 156 296 L 64 296 Q 52 296 52 284 Z"
                        fill="none"
                        stroke="#22d3ee"
                        strokeWidth="2"
                      />
                      <line x1="52" y1="224" x2="168" y2="224" stroke="#22d3ee" strokeWidth="1.6" />
                      {[82, 138].map((cx) => (
                        <circle
                          key={`th-${cx}`}
                          cx={cx}
                          cy="264"
                          r="11"
                          fill={isSelected("ent-holes") ? "rgba(34,211,238,0.16)" : "none"}
                          stroke={isSelected("ent-holes") ? "#67e8f9" : "#22d3ee"}
                          strokeWidth={isSelected("ent-holes") ? "2.5" : "1.8"}
                          onClick={(e) => {
                            e.stopPropagation();
                            setSelectedId("ent-holes");
                          }}
                        />
                      ))}
                    </g>

                    {/* Right View (Top-Right) */}
                    <g
                      className="cursor-pointer"
                      onClick={() => setSelectedId("view-right")}
                    >
                      <rect
                        x="220"
                        y="48"
                        width="104"
                        height="112"
                        rx="2"
                        fill="none"
                        stroke={isSelected("view-right") ? "#38bdf8" : "transparent"}
                        strokeDasharray="4 3"
                        strokeWidth="1.2"
                      />
                      <path
                        d="M 238 60 L 252 60 L 252 126 Q 252 132 258 132 L 310 132 L 310 146 L 238 146 Z"
                        fill="none"
                        stroke={
                          isSelected("ent-fillet") || isSelected("feat-sketch1")
                            ? "#67e8f9"
                            : "#22d3ee"
                        }
                        strokeWidth="2"
                      />
                    </g>

                    {/* Dimensions & Extension Lines (stripped when Strip Dim Lines is ON) */}
                    {showDimensions && !stripDimLines && (
                      <g fontSize="10" fontFamily="JetBrains Mono, monospace">
                        {/* Width 40.0 above Front */}
                        <line x1="52" y1="30" x2="52" y2="56" stroke="#f59e0b" strokeWidth="0.9" />
                        <line x1="168" y1="30" x2="168" y2="56" stroke="#f59e0b" strokeWidth="0.9" />
                        <line x1="52" y1="36" x2="168" y2="36" stroke="#f59e0b" strokeWidth="1" />
                        <rect x="92" y="28" width="36" height="15" rx="2" fill="#18181b" stroke="#f59e0b" strokeWidth="0.8" />
                        <text x="110" y="39" fill="#fcd34d" textAnchor="middle">40.0</text>

                        {/* Hole pitch 25.0 */}
                        <line x1="82" y1="162" x2="82" y2="178" stroke="#f59e0b" strokeWidth="0.9" />
                        <line x1="138" y1="162" x2="138" y2="178" stroke="#f59e0b" strokeWidth="0.9" />
                        <line x1="82" y1="172" x2="138" y2="172" stroke="#f59e0b" strokeWidth="1" />
                        <rect x="92" y="164" width="36" height="15" rx="2" fill="#18181b" stroke="#f59e0b" strokeWidth="0.8" />
                        <text x="110" y="175" fill="#fcd34d" textAnchor="middle">25.0</text>

                        {/* Diameter Ø10 callout */}
                        <line x1="147" y1="84" x2="188" y2="48" stroke="#f59e0b" strokeWidth="1" />
                        <rect x="184" y="34" width="32" height="15" rx="2" fill="#18181b" stroke="#f59e0b" strokeWidth="0.8" />
                        <text x="200" y="45" fill="#fcd34d" textAnchor="middle">Ø10</text>

                        {/* Wall thickness 6.0 on Right View */}
                        <line x1="238" y1="36" x2="252" y2="36" stroke="#f59e0b" strokeWidth="1" />
                        <rect x="231" y="18" width="28" height="15" rx="2" fill="#18181b" stroke="#f59e0b" strokeWidth="0.8" />
                        <text x="245" y="29" fill="#fcd34d" textAnchor="middle">6.0</text>
                      </g>
                    )}

                    {/* Association Arrows */}
                    {showLinks && !stripDimLines && (
                      <g stroke="#4ade80" strokeWidth="1.2" fill="none">
                        <path d="M 192 50 Q 178 72 151 87" strokeDasharray="3 2" />
                        <circle cx="149" cy="88" r="2.5" fill="#4ade80" />
                        <path d="M 176 232 Q 160 245 147 256" strokeDasharray="3 2" />
                        <circle cx="146" cy="257" r="2.5" fill="#4ade80" />
                      </g>
                    )}
                  </svg>
                ) : domainMode === "weldment" ? (
                  <svg viewBox="0 0 360 360" className="w-full max-w-[340px] h-auto">
                    <rect width="360" height="360" fill="#09090b" rx="4" />
                    {/* Front Elevation */}
                    <rect x="55" y="40" width="250" height="120" fill="none" stroke="#22d3ee" strokeWidth="2.4" />
                    <rect x="65" y="50" width="230" height="110" fill="none" stroke="#22d3ee" strokeWidth="1.2" />
                    {/* Top Plan */}
                    <rect x="55" y="200" width="250" height="115" fill="none" stroke="#22d3ee" strokeWidth="2.4" />
                    <rect x="65" y="210" width="230" height="95" fill="none" stroke="#22d3ee" strokeWidth="1.2" />
                    {showDimensions && !stripDimLines && (
                      <g fontSize="10" fontFamily="JetBrains Mono, monospace">
                        <line x1="55" y1="26" x2="305" y2="26" stroke="#f59e0b" strokeWidth="1" />
                        <rect x="155" y="18" width="50" height="15" rx="2" fill="#18181b" stroke="#f59e0b" strokeWidth="0.8" />
                        <text x="180" y="29" fill="#fcd34d" textAnchor="middle">600.0</text>
                        <rect x="132" y="168" width="96" height="16" rx="2" fill="#18181b" stroke="#f59e0b" strokeWidth="0.8" />
                        <text x="180" y="179" fill="#fcd34d" textAnchor="middle">40x40x3 SHS</text>
                      </g>
                    )}
                  </svg>
                ) : (
                  <svg viewBox="0 0 360 360" className="w-full max-w-[340px] h-auto">
                    <rect width="360" height="360" fill="#09090b" rx="4" />
                    {/* Flat pattern */}
                    <rect x="50" y="55" width="180" height="230" rx="4" fill="none" stroke="#22d3ee" strokeWidth="2.2" />
                    <line x1="50" y1="125" x2="230" y2="125" stroke="#38bdf8" strokeDasharray="5 4" strokeWidth="1.6" />
                    <circle cx="95" cy="90" r="10" fill="none" stroke="#22d3ee" strokeWidth="1.8" />
                    <circle cx="185" cy="90" r="10" fill="none" stroke="#22d3ee" strokeWidth="1.8" />
                    {/* Folded side */}
                    <path d="M 275 55 L 285 55 L 285 275 L 325 275 L 325 285 L 275 285 Z" fill="none" stroke="#22d3ee" strokeWidth="2" />
                    {showDimensions && !stripDimLines && (
                      <g fontSize="10" fontFamily="JetBrains Mono, monospace">
                        <rect x="85" y="132" width="110" height="16" rx="2" fill="#18181b" stroke="#f59e0b" strokeWidth="0.8" />
                        <text x="140" y="143" fill="#fcd34d" textAnchor="middle">BEND UP 90° R2.0</text>
                        <rect x="268" y="30" width="44" height="15" rx="2" fill="#18181b" stroke="#f59e0b" strokeWidth="0.8" />
                        <text x="290" y="41" fill="#fcd34d" textAnchor="middle">t = 2.0</text>
                      </g>
                    )}
                  </svg>
                )}
              </div>
            </section>

            {/* Center-Right: 3D Parametric Viewport */}
            <section className="lg:col-span-3 bg-zinc-900/60 border-b lg:border-b-0 lg:border-r border-zinc-800 p-3 flex flex-col">
              <div className="flex items-center justify-between text-xs text-zinc-400 pb-2 border-b border-zinc-800/80">
                <span className="inline-flex items-center gap-1.5 text-zinc-200 font-medium">
                  <Box className="w-3.5 h-3.5 text-cyan-400" />
                  3D Solid Preview
                </span>
                <span className="text-[11px] text-zinc-500">Isometric</span>
              </div>

              <div className="flex-1 flex flex-col items-center justify-center py-3 relative">
                {domainMode === "part" ? (
                  <svg viewBox="0 0 260 260" className="w-full max-w-[230px] h-auto">
                    <defs>
                      <linearGradient id="metalLight" x1="0" y1="0" x2="1" y2="1">
                        <stop offset="0%" stopColor="#cbd5e1" />
                        <stop offset="100%" stopColor="#64748b" />
                      </linearGradient>
                      <linearGradient id="metalDark" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="#94a3b8" />
                        <stop offset="100%" stopColor="#475569" />
                      </linearGradient>
                    </defs>
                    {/* Base plate top */}
                    <polygon
                      points="45,170 140,122 225,165 130,213"
                      fill="url(#metalLight)"
                      stroke="#0f172a"
                      strokeWidth="1.5"
                    />
                    {/* Base plate thickness */}
                    <polygon
                      points="45,170 130,213 130,226 45,183"
                      fill="#475569"
                      stroke="#0f172a"
                      strokeWidth="1.5"
                    />
                    <polygon
                      points="130,213 225,165 225,178 130,226"
                      fill="#334155"
                      stroke="#0f172a"
                      strokeWidth="1.5"
                    />
                    {/* Vertical flange */}
                    <polygon
                      points="126,48 212,92 212,158 126,115"
                      fill="url(#metalLight)"
                      stroke="#0f172a"
                      strokeWidth="1.5"
                    />
                    <polygon
                      points="114,54 126,48 126,115 114,121"
                      fill="url(#metalDark)"
                      stroke="#0f172a"
                      strokeWidth="1.5"
                    />
                    <polygon
                      points="114,54 200,98 212,92 126,48"
                      fill="#e2e8f0"
                      stroke="#0f172a"
                      strokeWidth="1.5"
                    />
                    {/* Holes highlighted when Mounting Holes or Cut-Extrude1 selected */}
                    {[
                      [152, 86],
                      [188, 104],
                    ].map(([hx, hy], idx) => (
                      <ellipse
                        key={`vh-${idx}`}
                        cx={hx}
                        cy={hy}
                        rx="7"
                        ry="10"
                        fill={
                          isSelected("ent-holes") || isSelected("feat-cut1")
                            ? "#0891b2"
                            : "#1e293b"
                        }
                        stroke={
                          isSelected("ent-holes") || isSelected("feat-cut1")
                            ? "#67e8f9"
                            : "#0f172a"
                        }
                        strokeWidth="1.4"
                      />
                    ))}
                    {[
                      [100, 168],
                      [158, 168],
                    ].map(([hx, hy], idx) => (
                      <ellipse
                        key={`bh-${idx}`}
                        cx={hx}
                        cy={hy}
                        rx="10"
                        ry="6"
                        fill={
                          isSelected("ent-holes") || isSelected("feat-cut1")
                            ? "#0891b2"
                            : "#1e293b"
                        }
                        stroke={
                          isSelected("ent-holes") || isSelected("feat-cut1")
                            ? "#67e8f9"
                            : "#0f172a"
                        }
                        strokeWidth="1.4"
                      />
                    ))}
                  </svg>
                ) : domainMode === "weldment" ? (
                  <svg viewBox="0 0 260 260" className="w-full max-w-[230px] h-auto">
                    {/* Isometric weldment frame */}
                    <g stroke="#38bdf8" strokeWidth="6" strokeLinecap="round" fill="none">
                      <line x1="60" y1="90" x2="170" y2="55" />
                      <line x1="170" y1="55" x2="215" y2="95" />
                      <line x1="215" y1="95" x2="105" y2="130" />
                      <line x1="105" y1="130" x2="60" y2="90" />
                      <line x1="60" y1="90" x2="60" y2="190" />
                      <line x1="105" y1="130" x2="105" y2="230" />
                      <line x1="215" y1="95" x2="215" y2="195" />
                      <line x1="170" y1="55" x2="170" y2="155" />
                    </g>
                  </svg>
                ) : (
                  <svg viewBox="0 0 260 260" className="w-full max-w-[230px] h-auto">
                    <polygon
                      points="50,155 155,105 220,140 115,190"
                      fill="#94a3b8"
                      stroke="#0f172a"
                      strokeWidth="1.5"
                    />
                    <polygon
                      points="155,55 220,90 220,140 155,105"
                      fill="#cbd5e1"
                      stroke="#0f172a"
                      strokeWidth="1.5"
                    />
                    <circle cx="176" cy="84" r="6" fill="#1e293b" />
                    <circle cx="202" cy="98" r="6" fill="#1e293b" />
                  </svg>
                )}

                {/* XYZ Triad */}
                <div className="w-full flex items-center justify-between text-[11px] font-mono text-zinc-400 pt-2">
                  <span>
                    <span className="text-red-400">X</span>{" "}
                    <span className="text-emerald-400">Y</span>{" "}
                    <span className="text-sky-400">Z</span>
                  </span>
                  <span>Volume: Match</span>
                </div>
              </div>
            </section>

            {/* Right Dock: Inspector & Checks */}
            <aside className="lg:col-span-2 bg-zinc-900/95 p-3 flex flex-col justify-between gap-4">
              <div className="flex flex-col gap-3">
                <div className="text-xs font-semibold text-zinc-200 border-b border-zinc-800 pb-2">
                  Inspector
                </div>

                <div className="flex flex-col gap-2 text-xs">
                  <div>
                    <div className="text-zinc-500">Selected</div>
                    <div className="text-zinc-100 font-medium mt-0.5">
                      {selectedItem.label}
                    </div>
                  </div>
                  <div>
                    <div className="text-zinc-500">Type</div>
                    <div className="text-zinc-300 mt-0.5">{selectedItem.roleOrType}</div>
                  </div>
                  <div>
                    <div className="text-zinc-500">Plane / View</div>
                    <div className="text-zinc-300 mt-0.5">{selectedItem.plane}</div>
                  </div>
                  <div>
                    <div className="text-zinc-500">Calibrated Value</div>
                    <div className="text-amber-300 font-mono mt-0.5">
                      {selectedItem.dimensionMm}
                    </div>
                  </div>
                  <div>
                    <div className="text-zinc-500">Evidence</div>
                    <div className="text-zinc-300 mt-0.5">{selectedItem.evidence}</div>
                  </div>
                  <div>
                    <div className="text-zinc-500">Notes</div>
                    <div className="text-zinc-400 mt-0.5 leading-relaxed">
                      {selectedItem.notes}
                    </div>
                  </div>
                </div>
              </div>

              <div className="border-t border-zinc-800 pt-3 flex flex-col gap-1.5 text-xs">
                <div className="font-semibold text-zinc-200 mb-0.5">
                  Engineering Checks
                </div>
                <div className="flex items-center gap-1.5 text-emerald-400">
                  <Check className="w-3.5 h-3.5 shrink-0" />
                  <span>Cross-view width aligned</span>
                </div>
                <div className="flex items-center gap-1.5 text-emerald-400">
                  <Check className="w-3.5 h-3.5 shrink-0" />
                  <span>Units calibrated (mm)</span>
                </div>
                <div className="flex items-center gap-1.5 text-emerald-400">
                  <Check className="w-3.5 h-3.5 shrink-0" />
                  <span>SolidWorks volume match</span>
                </div>
              </div>
            </aside>
          </div>
        </div>
      )}
    </div>
  );
}
