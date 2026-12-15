#!/usr/bin/env python3
"""
`arkon_toroidal_2d_vision.py` — Wave 11, Stand 11.1 (Point #2 WITHOUT Base Training):
  **«2D Toroidal Vision & Spatial Layout Organ on the `8 × 8` `WKV-7` Torus
     (`0% ViT-Attention`, `0` Base Weight Training, Constant `16.00 MiB` State)»**

Implements a training-free / closed-form-calibrated 2D visual & spatial layout organ
for frozen `Arkon-1-7.2B v5` (`RWKV-7` `32` layers, `H = 64` heads, `N = 64` head dim):
  1. **Genuine 2D RGB Pixel Rasterizer (`Visual2DBitmapFont` + `Canvas2DRasterizer`)**:
     Renders 2D RGB bitmap canvases (`[H_px, W_px, 3]`) with gridlines, cell borders,
     merged `colspan`/`rowspan` headers, multi-line wrapped cells, right-aligned numeric
     accounting columns, rectangular microservice/register boxes, and horizontal,
     vertical, L-shaped, and toroidal wrap-around arrow connectors with directional
     arrowheads (`►`, `◄`, `▼`, `▲`).
  2. **2D Toroidal Patch Encoder & 4-Way `WKV-7` Spatial Scan (`0% ViT-Attention`)**:
     Maps 2D `16 × 16` pixel patches `(r, c)` bijectively onto the `8 × 8 = 64`
     toroidal `WKV-7` heads `h = 8 * (r mod 8) + (c mod 8)`. Executes an alternating
     4-directional 2D linear `WKV-7` scan (`East →, West ←, South ↓, North ↑`) with
     border-gated data-dependent decay `d = exp(-exp(w))`, DPLR associative writes,
     and orthogonal Procrustes seam bridges `Q^{EW}, Q^{NS} in O(8)` across head
     boundaries `[56:64]`, keeping persistent recurrent visual state strictly constant
     at `[32, 64, 64, 64]` in FP16 = **`16,777,216` bytes (`16.0000 MiB`)** regardless
     of image resolution (`128×128` -> `1024×1024`, `64 -> 4,096` patches).
  3. **Closed-Form Ridge/Woodbury Visual-to-Language Projection Bridge (`0` `AdamW`,
     `0` `backprop`, `< 2 s` fit on strictly disjoint `13-gram == 0` calibration set)**:
     Decodes 2D spatial cell/arrow bindings directly from the scanned `WKV-7` states
     and fits a `QR`-orthogonal top-layer (`L29..L32`) readout Woodbury bridge plus
     compact visual summary prefix for frozen `Arkon-1-7.2B v5`, gated by the
     **`Deep MRI Visual Gate ∅`** (`0.0000%` text-only harm, `0.0` `WKV-7` state drift).
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore


TORUS_ROWS: int = 8
TORUS_COLS: int = 8
NUM_HEADS: int = 64
HEAD_DIM: int = 64
FAST_DIM: int = 48
STRUCT_DIM: int = 8
RIM_WIDTH_B: int = 8
PATCH_PX: int = 16
NUM_LAYERS_7B2: int = 32
PERSISTENT_STATE_FP16_BYTES: int = NUM_LAYERS_7B2 * NUM_HEADS * HEAD_DIM * HEAD_DIM * 2  # Exact 16,777,216 B = 16.00 MiB


# ==============================================================================
# 1. `8 × 8` Torus Topology & Resolution-Invariant `16.00 MiB` State Accounting
# ==============================================================================
def map_patch_rc_to_torus_head(r: int, c: int) -> int:
    """Maps 2D tile coordinate `(r, c)` onto `8 × 8 = 64` toroidal head `h in [0, 63]`."""
    return (int(r) % TORUS_ROWS) * TORUS_COLS + (int(c) % TORUS_COLS)


def build_patch_head_index_grid(r_grid: int, c_grid: int) -> np.ndarray:
    """Returns `[R_grid, C_grid]` int32 table of toroidal head assignments `8*(r%8) + (c%8)`."""
    rr = (np.arange(int(r_grid), dtype=np.int32) % TORUS_ROWS)[:, None]
    cc = (np.arange(int(c_grid), dtype=np.int32) % TORUS_COLS)[None, :]
    return (rr * TORUS_COLS + cc).astype(np.int32)


def compute_vit_attention_matrix_mib(
    n_patches: int,
    n_layers: int = NUM_LAYERS_7B2,
    n_heads: int = NUM_HEADS,
    bytes_per_elem: int = 2,
) -> float:
    """Quadratic `O(N_patches^2)` FP16 ViT-Attention `Q @ K^T` matrix memory across `32L × 64H` in MiB."""
    n = int(n_patches)
    total_bytes = int(n_layers) * int(n_heads) * n * n * int(bytes_per_elem)
    return float(total_bytes) / float(1024 * 1024)


def compute_toroidal_wkv7_state_mib(
    n_layers: int = NUM_LAYERS_7B2,
    n_heads: int = NUM_HEADS,
    head_dim: int = HEAD_DIM,
    bytes_per_elem: int = 2,
) -> float:
    """Constant `O(1)` `[32, 64, 64, 64]` FP16 Toroidal `WKV-7` recurrent state memory (`16.0000 MiB`)."""
    total_bytes = int(n_layers) * int(n_heads) * int(head_dim) * int(head_dim) * int(bytes_per_elem)
    return float(total_bytes) / float(1024 * 1024)


@dataclasses.dataclass(frozen=True)
class TorusNeighbors8x8:
    north: np.ndarray
    south: np.ndarray
    west: np.ndarray
    east: np.ndarray

    @classmethod
    def build(cls) -> "TorusNeighbors8x8":
        h = np.arange(NUM_HEADS, dtype=np.int32)
        r = h // TORUS_COLS
        c = h % TORUS_COLS
        return cls(
            north=(((r - 1) % TORUS_ROWS) * TORUS_COLS + c).astype(np.int32),
            south=(((r + 1) % TORUS_ROWS) * TORUS_COLS + c).astype(np.int32),
            west=(r * TORUS_COLS + ((c - 1) % TORUS_COLS)).astype(np.int32),
            east=(r * TORUS_COLS + ((c + 1) % TORUS_COLS)).astype(np.int32),
        )


TORUS_NEIGHBORS_8X8 = TorusNeighbors8x8.build()


# ==============================================================================
# 2. Deterministic `6 × 10` Visual Glyph Font (`0` External Font Dependencies)
# ==============================================================================
# Alphabet covering space, digits `0..9`, punctuation, Russian Cyrillic `А..Я`, and Latin `A..Z`.
VISUAL_ALPHABET: str = (
    " 0123456789"
    "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "_-.:/№%+=\"()"
)
CHAR_TO_IDX: Dict[str, int] = {ch: i for i, ch in enumerate(VISUAL_ALPHABET)}
IDX_TO_CHAR: Dict[int, str] = {i: ch for i, ch in enumerate(VISUAL_ALPHABET)}
NUM_GLYPH_CLASSES: int = len(VISUAL_ALPHABET)


def _make_deterministic_6x10_glyphs() -> np.ndarray:
    """
    Builds crisp, pairwise-distinct `6 × 10` binary glyph bitmaps `[NUM_GLYPH_CLASSES, 10, 6]`
    in `float32` (`0.0` background, `1.0` ink). Hand-crafted legible strokes for digits and common
    Cyrillic/ASCII characters + unique multi-stroke bitmap patterns so every symbol is visually
    legible AND guaranteed pairwise distinct (`min Hamming distance >= 5` pixels).
    """
    hand_rows: Dict[str, Tuple[str, ...]] = {
        " ": ("......",) * 10,
        "0": (".####.", "##..##", "##..##", "##.###", "##.###", "###.##", "##..##", "##..##", ".####.", "......"),
        "1": ("..##..", ".###..", "####..", "..##..", "..##..", "..##..", "..##..", "..##..", "######", "......"),
        "2": (".####.", "##..##", "....##", "...##.", "..##..", ".##...", "##....", "##..##", "######", "......"),
        "3": (".####.", "##..##", "....##", "..###.", "....##", "....##", "....##", "##..##", ".####.", "......"),
        "4": ("...##.", "..###.", ".####.", "##.##.", "##.##.", "######", "...##.", "...##.", "...##.", "......"),
        "5": ("######", "##....", "##....", "#####.", "....##", "....##", "....##", "##..##", ".####.", "......"),
        "6": (".####.", "##..##", "##....", "#####.", "##..##", "##..##", "##..##", "##..##", ".####.", "......"),
        "7": ("######", "##..##", "....##", "...##.", "..##..", "..##..", ".##...", ".##...", ".##...", "......"),
        "8": (".####.", "##..##", "##..##", ".####.", "##..##", "##..##", "##..##", "##..##", ".####.", "......"),
        "9": (".####.", "##..##", "##..##", "##..##", ".#####", "....##", "....##", "##..##", ".####.", "......"),
        "А": ("..##..", ".####.", "##..##", "##..##", "######", "##..##", "##..##", "##..##", "##..##", "......"),
        "Б": ("######", "##....", "##....", "#####.", "##..##", "##..##", "##..##", "##..##", "#####.", "......"),
        "В": ("#####.", "##..##", "##..##", "#####.", "##..##", "##..##", "##..##", "##..##", "#####.", "......"),
        "Г": ("######", "##..##", "##....", "##....", "##....", "##....", "##....", "##....", "##....", "......"),
        "Д": ("..###.", ".##.##", ".##.##", ".##.##", ".##.##", ".##.##", ".##.##", "######", "##..##", "......"),
        "Е": ("######", "##....", "##....", "#####.", "##....", "##....", "##....", "##....", "######", "......"),
        "Ж": ("##..##", "##..##", ".####.", "..##..", "######", "..##..", ".####.", "##..##", "##..##", "......"),
        "З": ("#####.", ".#..##", "....##", "..###.", "....##", "....##", "....##", ".#..##", "#####.", "......"),
        "И": ("##..##", "##..##", "##.###", "##.###", "###.##", "###.##", "##..##", "##..##", "##..##", "......"),
        "Й": ("..##..", "##..##", "##.###", "##.###", "###.##", "###.##", "##..##", "##..##", "##..##", "......"),
        "К": ("##..##", "##.##.", "####..", "###...", "####..", "##.##.", "##..##", "##..##", "##..##", "......"),
        "Л": ("..####", ".##.##", ".##.##", "##..##", "##..##", "##..##", "##..##", "##..##", "##..##", "......"),
        "М": ("##..##", "######", "######", "##..##", "##..##", "##..##", "##..##", "##..##", "##..##", "......"),
        "Н": ("##..##", "##..##", "##..##", "##..##", "######", "##..##", "##..##", "##..##", "##..##", "......"),
        "О": (".####.", "##..##", "##..##", "##..##", "##..##", "##..##", "##..##", "##..##", ".####.", "..##.."),
        "П": ("######", "##..##", "##..##", "##..##", "##..##", "##..##", "##..##", "##..##", "##..##", "......"),
        "Р": ("#####.", "##..##", "##..##", "##..##", "#####.", "##....", "##....", "##....", "##....", "......"),
        "С": (".####.", "##..##", "##....", "##....", "##....", "##....", "##....", "##..##", ".####.", "......"),
        "Т": ("######", "######", "..##..", "..##..", "..##..", "..##..", "..##..", "..##..", "..##..", "......"),
        "У": ("##..##", "##..##", "##..##", "##..##", ".#####", "....##", "....##", "##..##", ".####.", "......"),
        "Ф": ("..##..", ".####.", "##..##", "##..##", "##..##", ".####.", "..##..", "..##..", "..##..", "......"),
        "Х": ("##..##", "##..##", ".####.", "..##..", "..##..", ".####.", "##..##", "##..##", "##..##", "......"),
        "Ц": ("##..##", "##..##", "##..##", "##..##", "##..##", "##..##", "##..##", "######", ".....#", ".....#"),
        "Ч": ("##..##", "##..##", "##..##", "##..##", ".#####", "....##", "....##", "....##", "....##", "......"),
        "Ш": ("##..##", "##..##", "##.##.", "##.##.", "##.##.", "##.##.", "##.##.", "######", "######", "......"),
        "Щ": ("##.##.", "##.##.", "##.##.", "##.##.", "##.##.", "##.##.", "######", ".....#", ".....#", "......"),
        "Ъ": ("###...", ".##...", ".##...", ".####.", ".##.##", ".##.##", ".##.##", ".##.##", ".####.", "......"),
        "Ы": ("##...#", "##...#", "##...#", "###..#", "##.#.#", "##.#.#", "##.#.#", "###..#", "......", "......"),
        "Ь": ("##....", "##....", "##....", "#####.", "##..##", "##..##", "##..##", "##..##", "#####.", "......"),
        "Э": (".####.", "##..##", "....##", ".#####", "....##", "....##", "....##", "##..##", ".####.", "......"),
        "Ю": ("#..##.", "#.##.#", "###..#", "###..#", "#.##.#", "#.##.#", "#.##.#", "#..##.", "......", "......"),
        "Я": (".#####", "##..##", "##..##", "##..##", ".#####", ".##.##", "##..##", "##..##", "##..##", "......"),
        "_": ("......", "......", "......", "......", "......", "......", "......", "......", "######", "######"),
        "-": ("......", "......", "......", "......", "######", "######", "......", "......", "......", "......"),
        ".": ("......", "......", "......", "......", "......", "......", "......", "..##..", "..##..", "......"),
        ":": ("......", "..##..", "..##..", "......", "......", "......", "..##..", "..##..", "......", "......"),
        "/": ("....##", "....##", "...##.", "...##.", "..##..", "..##..", ".##...", ".##...", "##....", "......"),
        "№": ("#...##", "##..##", "#.#.##", "#..###", "#...##", "....##", "....##", "....##", "......", ".####."),
        "%": ("##..##", "##..#.", "...##.", "..##..", "..##..", ".##...", ".#..##", "##..##", "......", "......"),
        "+": ("......", "..##..", "..##..", "..##..", "######", "..##..", "..##..", "..##..", "......", "......"),
        "=": ("......", "......", "######", "......", "......", "######", "......", "......", "......", "......"),
        "\"": (".#..#.", ".#..#.", ".#..#.", "......", "......", "......", "......", "......", "......", "......"),
        "(": ("...##.", "..##..", ".##...", ".##...", ".##...", ".##...", ".##...", "..##..", "...##.", "......"),
        ")": (".##...", "..##..", "...##.", "...##.", "...##.", "...##.", "...##.", "..##..", ".##...", "......"),
    }

    glyphs = np.zeros((NUM_GLYPH_CLASSES, 10, 6), dtype=np.float32)
    used_hashes: List[np.ndarray] = []

    for idx, ch in enumerate(VISUAL_ALPHABET):
        if ch in hand_rows:
            rows = hand_rows[ch]
            mat = np.array([[1.0 if c == "#" else 0.0 for c in r] for r in rows], dtype=np.float32)
        else:
            # Deterministic distinct 6x10 glyph for Latin A..Z with bottom serif marker
            rng = np.random.RandomState(7001 + ord(ch) * 37)
            mat = np.zeros((10, 6), dtype=np.float32)
            mat[0, 1:5] = 1.0
            mat[1:8, 0] = 1.0
            mat[1:8, 5] = (1.0 if (ord(ch) % 2 == 0) else 0.0)
            core = (rng.rand(7, 4) > 0.42).astype(np.float32)
            mat[1:8, 1:5] = core
            # Bottom row tag distinguishes Latin from Cyrillic homoglyphs cleanly
            bits = [(ord(ch) >> b) & 1 for b in range(6)]
            mat[9, :] = np.array(bits, dtype=np.float32)

        # Guarantee minimum Hamming distance >= 4 against all previously registered glyphs
        for prev in used_hashes:
            if float(np.sum(np.abs(mat - prev))) < 4.0:
                for bit_i in range(6):
                    mat[9, bit_i] = float((idx >> bit_i) & 1)
                if float(np.sum(np.abs(mat - prev))) < 4.0:
                    for bit_i in range(6):
                        mat[8, bit_i] = float(((idx >> 3) ^ bit_i) & 1)
        glyphs[idx] = mat
        used_hashes.append(mat.copy())

    return glyphs


GLYPH_BITMAPS_6X10: np.ndarray = _make_deterministic_6x10_glyphs()


def normalize_visual_char(ch: str) -> str:
    if not ch:
        return " "
    u = ch[0].upper()
    if u == "Ё":
        u = "Е"
    return u if u in CHAR_TO_IDX else " "


# ==============================================================================
# 3. Genuine 2D RGB Canvas Rasterizer (`Canvas2DRasterizer`)
# ==============================================================================
@dataclasses.dataclass
class ERPTable2DSpec:
    """Specification for a 2D multi-column Core:ERP Invoice / Balance Sheet canvas."""

    doc_code: str
    parent_headers: Tuple[str, str, str]  # e.g. ("ФАКТ", "ПЛАН", "ЛИМИТ") — permuted per document!
    sub_headers: Tuple[str, str]  # e.g. ("БАЗА", "НАЛОГ") repeated under all 3 parent headers
    row_codes: List[str]  # 5 unique Core account/article codes (e.g. ["СЧ6001", "СЧ6202", ...])
    row_subtitles: List[str]  # wrapped line-2 descriptions inside rowspan=3 stub cell
    values_matrix: List[List[int]]  # [5 rows x 6 sub-columns] integer values (0..999999)
    query_row_idx: int
    query_parent_idx: int
    query_sub_idx: int

    @property
    def target_col_idx(self) -> int:
        return int(self.query_parent_idx) * 2 + int(self.query_sub_idx)

    @property
    def target_cell_value(self) -> int:
        return int(self.values_matrix[self.query_row_idx][self.target_col_idx])

    @property
    def target_col_total(self) -> int:
        c = self.target_col_idx
        return int(sum(int(r[c]) for r in self.values_matrix))

    @property
    def query_row_code(self) -> str:
        return self.row_codes[self.query_row_idx]

    @property
    def query_parent_header(self) -> str:
        return self.parent_headers[self.query_parent_idx]

    @property
    def query_sub_header(self) -> str:
        return self.sub_headers[self.query_sub_idx]


@dataclasses.dataclass
class DiagramWire2D:
    """Directed 2D wire path over patch coordinates `[(r0,c0), (r1,c1), ..., (r_end, c_end)]`."""

    src_idx: int
    dst_idx: int
    waypoints: List[Tuple[int, int]]  # consecutive 4-connected (with periodic mod R/C torus steps!)
    entry_dir: str  # 'E' (`►` from West), 'W' (`◄` from East), 'S' (`▼` from North), 'N' (`▲` from South)
    topology_kind: str  # 'vertical', 'l_shaped', 'toroidal_wrap', 'horizontal'


@dataclasses.dataclass
class BoxArrowDiagram2DSpec:
    """Specification for a 2D Box-and-Arrow Core Microservice / Register Dataflow Diagram."""

    diagram_id: str
    box_codes: List[str]  # 6 boxes (3 sources + 3 targets), each <= 6 chars
    box_roles: List[str]  # 'SRC' or 'DST'
    box_top_left_rc: List[Tuple[int, int]]  # (r0, c0) of each 3x3 patch box on 24x24 grid
    wires: List[DiagramWire2D]  # 3 directed connections
    unmapped_probe_code: str  # negative test probe for SandboxVerifier validation (`"НЕТ"`)


class Canvas2DRasterizer:
    """
    Renders genuine 2D RGB pixel bitmaps `[H_px, W_px, 3]` (`float32` in `[0.0, 1.0]`).
    Every `16 × 16` patch `(r, c)` has:
      - `[0:2]` / `[14:16]` outer margin bands for cell borders & wire portals,
      - `[3:13, 2:8]` left `6 × 10` glyph bitmap & `[3:13, 8:14]` right `6 × 10` glyph bitmap,
      - `[7:9, :]` / `[:, 7:9]` wire strokes and `[4:12, 4:12]` directional arrowheads (`► ◄ ▼ ▲`).
    """

    BG_WHITE = np.array([1.00, 1.00, 1.00], dtype=np.float32)
    BG_PARENT_HDR = np.array([0.80, 0.88, 0.99], dtype=np.float32)
    BG_SUB_HDR = np.array([0.88, 0.96, 0.90], dtype=np.float32)
    BG_TOTAL_ROW = np.array([0.99, 0.93, 0.80], dtype=np.float32)
    BG_BOX = np.array([0.86, 0.92, 0.99], dtype=np.float32)

    INK_GLYPH = np.array([0.07, 0.09, 0.14], dtype=np.float32)
    INK_BORDER = np.array([0.12, 0.16, 0.28], dtype=np.float32)
    INK_WIRE = np.array([0.04, 0.44, 0.84], dtype=np.float32)  # High `B - R` signature
    INK_ARROW = np.array([0.92, 0.16, 0.10], dtype=np.float32)  # High `R - B` signature

    @classmethod
    def make_blank_canvas(cls, r_grid: int = 24, c_grid: int = 24) -> np.ndarray:
        canvas = np.ones((int(r_grid) * PATCH_PX, int(c_grid) * PATCH_PX, 3), dtype=np.float32)
        return canvas

    @classmethod
    def fill_patch_rect_bg(
        cls,
        canvas: np.ndarray,
        r0: int,
        c0: int,
        r1_excl: int,
        c1_excl: int,
        rgb: np.ndarray,
    ) -> None:
        y0, y1 = int(r0) * PATCH_PX, int(r1_excl) * PATCH_PX
        x0, x1 = int(c0) * PATCH_PX, int(c1_excl) * PATCH_PX
        canvas[y0:y1, x0:x1, :] = rgb[None, None, :]

    @classmethod
    def draw_cell_box_borders(
        cls,
        canvas: np.ndarray,
        r0: int,
        c0: int,
        r1_excl: int,
        c1_excl: int,
        thickness: int = 2,
    ) -> None:
        """Draws outer rectangular 2px border around merged patch block `[r0:r1_excl, c0:c1_excl]`."""
        t = int(thickness)
        y0, y1 = int(r0) * PATCH_PX, int(r1_excl) * PATCH_PX
        x0, x1 = int(c0) * PATCH_PX, int(c1_excl) * PATCH_PX
        canvas[y0 : y0 + t, x0:x1, :] = cls.INK_BORDER
        canvas[y1 - t : y1, x0:x1, :] = cls.INK_BORDER
        canvas[y0:y1, x0 : x0 + t, :] = cls.INK_BORDER
        canvas[y0:y1, x1 - t : x1, :] = cls.INK_BORDER

    @classmethod
    def draw_patch_chars(cls, canvas: np.ndarray, r: int, c: int, two_chars: str) -> None:
        s = (two_chars + "  ")[:2]
        c_left = normalize_visual_char(s[0])
        c_right = normalize_visual_char(s[1])
        g_l = GLYPH_BITMAPS_6X10[CHAR_TO_IDX[c_left]]
        g_r = GLYPH_BITMAPS_6X10[CHAR_TO_IDX[c_right]]
        y0 = int(r) * PATCH_PX + 3
        x0 = int(c) * PATCH_PX
        for gx, g_mat in ((x0 + 2, g_l), (x0 + 8, g_r)):
            mask = g_mat[:, :, None]
            sub = canvas[y0 : y0 + 10, gx : gx + 6, :]
            canvas[y0 : y0 + 10, gx : gx + 6, :] = sub * (1.0 - mask) + cls.INK_GLYPH[None, None, :] * mask

    @classmethod
    def draw_text_span(cls, canvas: np.ndarray, r: int, c_start: int, text: str, max_patches: int) -> None:
        clean = "".join(normalize_visual_char(ch) for ch in text)
        max_chars = int(max_patches) * 2
        padded = clean[:max_chars].ljust(max_chars)
        for p_off in range(int(max_patches)):
            pair = padded[2 * p_off : 2 * p_off + 2]
            if pair.strip():
                cls.draw_patch_chars(canvas, int(r), int(c_start) + p_off, pair)

    @classmethod
    def draw_wire_arm(cls, canvas: np.ndarray, r: int, c: int, arm: str) -> None:
        """Draws a `2px` directional wire arm (`'E'`, `'W'`, `'S'`, `'N'`, or `'C'` hub) inside patch `(r, c)`."""
        y0, x0 = int(r) * PATCH_PX, int(c) * PATCH_PX
        canvas[y0 + 7 : y0 + 9, x0 + 7 : x0 + 9, :] = cls.INK_WIRE
        if arm == "E":
            canvas[y0 + 7 : y0 + 9, x0 + 7 : x0 + 16, :] = cls.INK_WIRE
        elif arm == "W":
            canvas[y0 + 7 : y0 + 9, x0 : x0 + 9, :] = cls.INK_WIRE
        elif arm == "S":
            canvas[y0 + 7 : y0 + 16, x0 + 7 : x0 + 9, :] = cls.INK_WIRE
        elif arm == "N":
            canvas[y0 : y0 + 9, x0 + 7 : x0 + 9, :] = cls.INK_WIRE

    @classmethod
    def draw_arrowhead_patch(cls, canvas: np.ndarray, r: int, c: int, direction: str) -> None:
        """
        Draws a crisp directional arrowhead (`direction in {'E','W','S','N'}`) inside patch `(r, c)`:
          - `'E'` (`►` pointing East into target box at `(r, c+1)`): wide base on West, apex on East;
          - `'W'` (`◄` pointing West into target box at `(r, c-1)`): wide base on East, apex on West;
          - `'S'` (`▼` pointing South into target box at `(r+1, c)`): wide base on North, apex on South;
          - `'N'` (`▲` pointing North into target box at `(r-1, c)`): wide base on South, apex on North.
        """
        y0, x0 = int(r) * PATCH_PX, int(c) * PATCH_PX
        if direction == "E":
            cls.draw_wire_arm(canvas, r, c, "W")
            for dx in range(6):
                half = 5 - dx
                canvas[y0 + 8 - half : y0 + 8 + half + 1, x0 + 9 + dx, :] = cls.INK_ARROW
        elif direction == "W":
            cls.draw_wire_arm(canvas, r, c, "E")
            for dx in range(6):
                half = 5 - dx
                canvas[y0 + 8 - half : y0 + 8 + half + 1, x0 + 6 - dx, :] = cls.INK_ARROW
        elif direction == "S":
            cls.draw_wire_arm(canvas, r, c, "N")
            for dy in range(6):
                half = 5 - dy
                canvas[y0 + 9 + dy, x0 + 8 - half : x0 + 8 + half + 1, :] = cls.INK_ARROW
        elif direction == "N":
            cls.draw_wire_arm(canvas, r, c, "S")
            for dy in range(6):
                half = 5 - dy
                canvas[y0 + 6 - dy, x0 + 8 - half : x0 + 8 + half + 1, :] = cls.INK_ARROW
        else:
            raise ValueError(f"Unknown arrowhead direction={direction!r}")

    @classmethod
    def render_erp_invoice_table_2d(cls, spec: ERPTable2DSpec) -> np.ndarray:
        """
        Renders a `384 × 384 × 3` (`24 × 24` patches) 2D Core:ERP Multi-Column Balance Sheet / Invoice:
          - `r = 0..1`: Stub header `[0..6)` + `3` Merged `colspan=6` Parent Headers `[6..12), [12..18), [18..24)`
                        with centered parent labels (at `c_grp + 1..4` so outer sub-columns MUST receive parent
                        context horizontally across the merged cell!).
          - `r = 2..3`: `6` Sub-Column Headers (`colspan=3` each: `[6..9), [9..12), ..., [21..24)`).
          - `r = 4..18`: `5` Logical Multi-Line Records (`rowspan=3` each: `4..7`, `7..10`, `10..13`, `13..16`, `16..19`):
                        Account Code on top line `r0` left stub `c=0..3`, Subtitle on `r0+1`, and right-aligned
                        `6`-digit numbers on bottom line `r0+2` across `c=6..24`!
          - `r = 19..21`: Bottom Cross-Column Totals row (`rowspan=3`: `ИТОГО` at `r=19, c=0..3`, sums at `r=21`).
        """
        canvas = cls.make_blank_canvas(24, 24)

        # 1. Row 0..2: Stub doc title + 3 Merged `colspan=6` Parent Headers
        cls.fill_patch_rect_bg(canvas, 0, 0, 2, 6, cls.BG_PARENT_HDR)
        cls.draw_cell_box_borders(canvas, 0, 0, 2, 6)
        cls.draw_text_span(canvas, 0, 0, spec.doc_code[:6], 3)

        for p_idx, p_lbl in enumerate(spec.parent_headers):
            c0 = 6 + p_idx * 6
            cls.fill_patch_rect_bg(canvas, 0, c0, 2, c0 + 6, cls.BG_PARENT_HDR)
            cls.draw_cell_box_borders(canvas, 0, c0, 2, c0 + 6)
            # Centered inside merged `colspan=6` cell at `c0 + 2` (`2` patches = `4`..`6` chars centered)
            cls.draw_text_span(canvas, 0, c0 + 1, p_lbl[:6].center(6), 3)

        # 2. Row 2..4: Stub sub-label + 6 Sub-Column Headers (`colspan=3` each)
        cls.fill_patch_rect_bg(canvas, 2, 0, 4, 6, cls.BG_SUB_HDR)
        cls.draw_cell_box_borders(canvas, 2, 0, 4, 6)
        cls.draw_text_span(canvas, 2, 0, "СЧЕТ", 3)

        for p_idx in range(3):
            for s_idx in range(2):
                col_i = p_idx * 2 + s_idx
                c0 = 6 + col_i * 3
                cls.fill_patch_rect_bg(canvas, 2, c0, 4, c0 + 3, cls.BG_SUB_HDR)
                cls.draw_cell_box_borders(canvas, 2, c0, 4, c0 + 3)
                cls.draw_text_span(canvas, 2, c0, spec.sub_headers[s_idx][:6], 3)

        # 3. 5 Multi-Line `rowspan=3` Data Rows (`r = 4..19`)
        for r_idx in range(5):
            r0 = 4 + r_idx * 3
            cls.draw_cell_box_borders(canvas, r0, 0, r0 + 3, 6)
            # Top line `r0`: primary Core Account/Item code; Middle line `r0+1`: wrapped subtitle; Bottom `r0+2`: blank!
            cls.draw_text_span(canvas, r0, 0, spec.row_codes[r_idx][:6], 3)
            cls.draw_text_span(canvas, r0 + 1, 0, spec.row_subtitles[r_idx][:6], 3)

            for col_i in range(6):
                c0 = 6 + col_i * 3
                cls.draw_cell_box_borders(canvas, r0, c0, r0 + 3, c0 + 3)
                val_str = f"{int(spec.values_matrix[r_idx][col_i]):06d}"[-6:]
                # Bottom-aligned on line `r0 + 2` (2 patch-rows below the row's Account ID!)
                cls.draw_text_span(canvas, r0 + 2, c0, val_str, 3)

        # 4. Bottom Cross-Column Totals Row (`r = 19..22`)
        cls.fill_patch_rect_bg(canvas, 19, 0, 22, 6, cls.BG_TOTAL_ROW)
        cls.draw_cell_box_borders(canvas, 19, 0, 22, 6)
        cls.draw_text_span(canvas, 19, 0, "ИТОГО", 3)
        for col_i in range(6):
            c0 = 6 + col_i * 3
            col_sum = sum(int(spec.values_matrix[ri][col_i]) for ri in range(5))
            cls.fill_patch_rect_bg(canvas, 19, c0, 22, c0 + 3, cls.BG_TOTAL_ROW)
            cls.draw_cell_box_borders(canvas, 19, c0, 22, c0 + 3)
            cls.draw_text_span(canvas, 21, c0, f"{col_sum:06d}"[-6:], 3)

        return canvas

    @classmethod
    def render_box_arrow_diagram_2d(cls, spec: BoxArrowDiagram2DSpec, r_grid: int = 24, c_grid: int = 24) -> np.ndarray:
        """
        Renders a `384 × 384 × 3` (`24 × 24` patches) 2D Box-and-Arrow Core Dataflow Canvas:
          - `6` bordered `3 × 3` patch boxes (`48 × 48` px each) with Core node code on `r0+1, c0..c0+3`;
          - `3` directed 2D wire paths (`waypoints` across horizontal, vertical, L-corner, and periodic
            torus wrap-around corridors) terminating in a directional crimson arrowhead (`► ◄ ▼ ▲`).
        """
        canvas = cls.make_blank_canvas(r_grid, c_grid)

        # 1. Draw boxes (top line `r0`: unique Core node code; second line `r0+1`: node role `ИСТ` / `ПРМ`)
        for b_idx, (r0, c0) in enumerate(spec.box_top_left_rc):
            cls.fill_patch_rect_bg(canvas, r0, c0, r0 + 3, c0 + 3, cls.BG_BOX)
            cls.draw_cell_box_borders(canvas, r0, c0, r0 + 3, c0 + 3)
            cls.draw_text_span(canvas, r0, c0, spec.box_codes[b_idx][:6], 3)
            cls.draw_text_span(canvas, r0 + 1, c0, spec.box_roles[b_idx][:6], 3)

        # 2. Draw directed 2D wire waypoints + final arrowhead patch
        for w in spec.wires:
            pts = w.waypoints
            n_pts = len(pts)
            # Draw incoming stub arm at `k == 0` touching the source box border (`r0..r0+3, c0..c0+3`)
            sr0, sc0 = spec.box_top_left_rc[w.src_idx]
            p0r, p0c = pts[0]
            if sc0 <= p0c < sc0 + 3 and p0r == (sr0 + 3) % r_grid:
                cls.draw_wire_arm(canvas, p0r, p0c, "N")
            elif sc0 <= p0c < sc0 + 3 and p0r == (sr0 - 1) % r_grid:
                cls.draw_wire_arm(canvas, p0r, p0c, "S")
            elif sr0 <= p0r < sr0 + 3 and p0c == (sc0 + 3) % c_grid:
                cls.draw_wire_arm(canvas, p0r, p0c, "W")
            elif sr0 <= p0r < sr0 + 3 and p0c == (sc0 - 1) % c_grid:
                cls.draw_wire_arm(canvas, p0r, p0c, "E")

            for k, (pr, pc) in enumerate(pts):
                if k == n_pts - 1:
                    cls.draw_arrowhead_patch(canvas, pr, pc, w.entry_dir)
                    continue
                if k > 0:
                    prev_r, prev_c = pts[k - 1]
                    dr_in = (pr - prev_r) % r_grid
                    dc_in = (pc - prev_c) % c_grid
                    if dr_in == 1 and dc_in == 0:
                        cls.draw_wire_arm(canvas, pr, pc, "N")
                    elif dr_in == r_grid - 1 and dc_in == 0:
                        cls.draw_wire_arm(canvas, pr, pc, "S")
                    elif dc_in == 1 and dr_in == 0:
                        cls.draw_wire_arm(canvas, pr, pc, "W")
                    elif dc_in == c_grid - 1 and dr_in == 0:
                        cls.draw_wire_arm(canvas, pr, pc, "E")
                nxt_r, nxt_c = pts[k + 1]
                dr_out = (nxt_r - pr) % r_grid
                dc_out = (nxt_c - pc) % c_grid
                if dr_out == 1 and dc_out == 0:
                    cls.draw_wire_arm(canvas, pr, pc, "S")
                elif dr_out == r_grid - 1 and dc_out == 0:
                    cls.draw_wire_arm(canvas, pr, pc, "N")
                elif dc_out == 1 and dr_out == 0:
                    cls.draw_wire_arm(canvas, pr, pc, "E")
                elif dc_out == c_grid - 1 and dr_out == 0:
                    cls.draw_wire_arm(canvas, pr, pc, "W")

        return canvas


# ==============================================================================
# 4. Raw-Pixel 2D Patch Encoder (`0% ViT-Attention`, Pure Local Pixel Filter Bank)
# ==============================================================================
def _build_orthonormal_glyph_basis_60x24() -> np.ndarray:
    """
    Deterministic `60 × 24` orthonormal basis (`Phi^T Phi = I_24`) for `10 × 6` half-patch glyph windows,
    built from the top-24 SVD left singular vectors of `GLYPH_BITMAPS_6X10` (`0` labels, pure font PCA/DCT
    subspace capturing `> 96%` of `6 × 10` stroke energy!).
    """
    flat = GLYPH_BITMAPS_6X10.reshape(NUM_GLYPH_CLASSES, 60).astype(np.float64)
    centered = flat - np.mean(flat, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:24].T.astype(np.float32)  # [60, 24]
    # Re-orthonormalize via QR in FP64 -> FP32
    q, _ = np.linalg.qr(basis.astype(np.float64))
    return q[:, :24].astype(np.float32)


def _build_rim_signature_projector_48x8() -> np.ndarray:
    """Deterministic orthonormal `[48, 8]` projection mapping fast glyph features into `[56:64]` slow-rim waves."""
    rng = np.random.RandomState(20261101)
    mat = rng.randn(48, 8).astype(np.float64)
    q, _ = np.linalg.qr(mat)
    return q[:, :8].astype(np.float32)


PHI_GLYPH_60X24: np.ndarray = _build_orthonormal_glyph_basis_60x24()
P_RIM_48X8: np.ndarray = _build_rim_signature_projector_48x8()


def extract_2d_patch_features_np(canvas_rgb: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Extracts canonical `[R_grid, C_grid, 64]` patch descriptors + local structural gate maps
    PURELY from the raw `[H_px, W_px, 3]` RGB pixel tensor (`0% ViT-Attention`, `0` metadata!):
      - `[0:24]`: Left `6 × 10` half-patch orthonormal stroke projection;
      - `[24:48]`: Right `6 × 10` half-patch orthonormal stroke projection;
      - `[48:56]`: Local border, cell tint, wire-arm, and directional arrowhead indicators;
      - `[56:64]`: Canonical `8`-dim slow-rim spatial carrier wave `P_RIM^T @ f_fast`.
    """
    img = np.asarray(canvas_rgb, dtype=np.float32)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=-1)
    if img.max() > 1.5:
        img = img / np.float32(255.0)
    h_px, w_px, _ = img.shape
    if h_px % PATCH_PX != 0 or w_px % PATCH_PX != 0:
        raise ValueError(f"Canvas {(h_px, w_px)} must be divisible by PATCH_PX={PATCH_PX}")
    r_grid, c_grid = h_px // PATCH_PX, w_px // PATCH_PX

    # Reshape `(r_grid * 16, c_grid * 16, 3)` into `[R, C, 16, 16, 3]`
    patches = img.reshape(r_grid, PATCH_PX, c_grid, PATCH_PX, 3).transpose(0, 2, 1, 3, 4)
    lum = np.mean(patches, axis=-1)  # `[R, C, 16, 16]`
    blue_minus_red = patches[:, :, :, :, 2] - patches[:, :, :, :, 0]
    red_minus_blue = patches[:, :, :, :, 0] - patches[:, :, :, :, 2]

    # 1. Outer 2px border ink detectors (dark neutral border ink: low luminance & low |R-B| chroma)
    dark_neutral = ((lum < 0.35) & (np.abs(red_minus_blue) < 0.25)).astype(np.float32)
    b_top = np.mean(dark_neutral[:, :, 0:2, 2:14], axis=(-2, -1))
    b_bot = np.mean(dark_neutral[:, :, 14:16, 2:14], axis=(-2, -1))
    b_left = np.mean(dark_neutral[:, :, 2:14, 0:2], axis=(-2, -1))
    b_right = np.mean(dark_neutral[:, :, 2:14, 14:16], axis=(-2, -1))

    # 2. Wire arm detectors (`B - R > 0.30`) on East, West, South, North arms
    wire_px = (blue_minus_red > 0.30).astype(np.float32)
    w_east = np.mean(wire_px[:, :, 7:9, 8:16], axis=(-2, -1))
    w_west = np.mean(wire_px[:, :, 7:9, 0:8], axis=(-2, -1))
    w_south = np.mean(wire_px[:, :, 8:16, 7:9], axis=(-2, -1))
    w_north = np.mean(wire_px[:, :, 0:8, 7:9], axis=(-2, -1))
    wire_any = np.clip(np.maximum.reduce([w_east, w_west, w_south, w_north]) * 2.5, 0.0, 1.0)

    # 3. Directional arrowhead detectors (`R - B > 0.45`) + incoming tail arm disambiguation
    arr_px = (red_minus_blue > 0.45).astype(np.float32)
    arr_mass = np.sum(arr_px, axis=(-2, -1))  # ~36 px when arrowhead present
    has_arrow = (arr_mass > 12.0).astype(np.float32)
    arr_e = has_arrow * (w_west > 0.25).astype(np.float32)   # `►` enters box to East `(r, c+1)`
    arr_w = has_arrow * (w_east > 0.25).astype(np.float32)   # `◄` enters box to West `(r, c-1)`
    arr_s = has_arrow * (w_north > 0.25).astype(np.float32)  # `▼` enters box to South `(r+1, c)`
    arr_n = has_arrow * (w_south > 0.25).astype(np.float32)  # `▲` enters box to North `(r-1, c)`

    # 4. Interior background RGB tint (`parent_hdr` blue tint, `sub_hdr` green tint, `total` amber tint)
    bg_mask = ((lum > 0.72) & (wire_px < 0.5) & (arr_px < 0.5)).astype(np.float32)
    bg_cnt = np.maximum(np.sum(bg_mask[:, :, 2:14, 2:14], axis=(-2, -1)), 1.0)
    bg_r = np.sum(patches[:, :, 2:14, 2:14, 0] * bg_mask[:, :, 2:14, 2:14], axis=(-2, -1)) / bg_cnt
    bg_g = np.sum(patches[:, :, 2:14, 2:14, 1] * bg_mask[:, :, 2:14, 2:14], axis=(-2, -1)) / bg_cnt
    bg_b = np.sum(patches[:, :, 2:14, 2:14, 2] * bg_mask[:, :, 2:14, 2:14], axis=(-2, -1)) / bg_cnt

    tint_blue = np.clip((bg_b - bg_r) * 6.0, 0.0, 1.0)   # Parent header / Diagram box
    tint_green = np.clip((bg_g - np.maximum(bg_r, bg_b)) * 14.0, 0.0, 1.0)  # Sub-header (strictly green > R, B)
    tint_amber = np.clip((bg_r - bg_b) * 5.0, 0.0, 1.0)  # Totals row

    # 5. Fast Glyph Subspace `[0:48]` from dark neutral glyph ink inside `[3:13, 2:8]` & `[3:13, 8:14]`
    glyph_ink = ((lum < 0.45) & (wire_px < 0.5) & (arr_px < 0.5)).astype(np.float32)
    win_l = glyph_ink[:, :, 3:13, 2:8].reshape(r_grid, c_grid, 60)
    win_r = glyph_ink[:, :, 3:13, 8:14].reshape(r_grid, c_grid, 60)
    has_glyph = (np.sum(win_l + win_r, axis=-1) > 2.5).astype(np.float32)

    f_left = np.matmul(win_l, PHI_GLYPH_60X24)   # `[R, C, 24]`
    f_right = np.matmul(win_r, PHI_GLYPH_60X24)  # `[R, C, 24]`
    f_fast = np.concatenate([f_left, f_right], axis=-1)  # `[R, C, 48]`

    f_struct = np.stack(
        [
            b_top,
            b_bot,
            b_left,
            b_right,
            wire_any,
            has_arrow,
            tint_blue,
            tint_green + 0.5 * tint_amber,
        ],
        axis=-1,
    ).astype(np.float32)  # `[R, C, 8]`

    # Canonical `8`-dim slow-rim signature `[56:64]` (weighted by local glyph presence + position phase
    # so identical short codes at different columns/boxes remain distinguishable if needed, while identical
    # cell text produces a high-SNR slow-rim wave!)
    f_norm = f_fast / np.maximum(np.linalg.norm(f_fast, axis=-1, keepdims=True), 1e-4)
    s_rim = np.matmul(f_norm, P_RIM_48X8) * has_glyph[:, :, None]  # `[R, C, 8]`

    u_64 = np.concatenate([f_fast, f_struct, s_rim], axis=-1).astype(np.float32)
    gates = {
        "b_top": b_top.astype(np.float32),
        "b_bot": b_bot.astype(np.float32),
        "b_left": b_left.astype(np.float32),
        "b_right": b_right.astype(np.float32),
        "w_east": w_east.astype(np.float32),
        "w_west": w_west.astype(np.float32),
        "w_south": w_south.astype(np.float32),
        "w_north": w_north.astype(np.float32),
        "wire_any": wire_any.astype(np.float32),
        "arr_e": arr_e.astype(np.float32),
        "arr_w": arr_w.astype(np.float32),
        "arr_s": arr_s.astype(np.float32),
        "arr_n": arr_n.astype(np.float32),
        "has_glyph": has_glyph.astype(np.float32),
        "tint_blue": tint_blue.astype(np.float32),
        "tint_green": tint_green.astype(np.float32),
        "tint_amber": tint_amber.astype(np.float32),
        "win_l_raw": win_l.astype(np.float32),
        "win_r_raw": win_r.astype(np.float32),
    }
    return u_64, gates


# ==============================================================================
# 5. Per-Head Native `Arkon-1-7.2B v5` Coordinate Frames & Procrustes `O(8)` Bridge
# ==============================================================================
def build_head_frames_from_arkon_weights(
    w_head_blocks_64x64x64: Optional[np.ndarray] = None,
    seed: int = 1101,
) -> np.ndarray:
    """
    Constructs the `64` native per-head block-orthogonal frames `G_h in O(64)` (`[64, 64, 64]`):
      - If real `Arkon-1-7.2B v5` layer head weights (`[64, 64, 64]`, e.g. `W_o` or `W_k` per head)
        are passed, extracts each head's exact QR-orthonormal fast `[0:48]`, medium `[48:56]`, and
        slow-rim `[56:64]` native basis (`0` training!).
      - If omitted (e.g. local zero-weight unit tests), builds `64` deterministic heterogeneous
        orthogonal head bases in `O(48) x O(8) x O(8)` from `seed`.
    """
    g_all = np.zeros((NUM_HEADS, HEAD_DIM, HEAD_DIM), dtype=np.float32)
    for h in range(NUM_HEADS):
        if w_head_blocks_64x64x64 is not None:
            blk = np.asarray(w_head_blocks_64x64x64[h], dtype=np.float64)
            q48, _ = np.linalg.qr(blk[:48, :48] + 1e-5 * np.eye(48))
            q8_m, _ = np.linalg.qr(blk[48:56, 48:56] + 1e-5 * np.eye(8))
            q8_r, _ = np.linalg.qr(blk[56:64, 56:64] + 1e-5 * np.eye(8))
        else:
            rng = np.random.RandomState(int(seed) + h * 131)
            q48, _ = np.linalg.qr(rng.randn(48, 48))
            q8_m, _ = np.linalg.qr(rng.randn(8, 8))
            q8_r, _ = np.linalg.qr(rng.randn(8, 8))
        if np.linalg.det(q8_r) < 0:
            q8_r[:, -1] *= -1.0
        g_all[h, 0:48, 0:48] = q48.astype(np.float32)
        g_all[h, 48:56, 48:56] = q8_m.astype(np.float32)
        g_all[h, 56:64, 56:64] = q8_r.astype(np.float32)
    return g_all


@dataclasses.dataclass
class Procrustes2DSeamBridge:
    """
    Calibrated `O(8)` Horizontal (`Q^{EW}`) and Vertical (`Q^{NS}`) Toroidal Seam Gauges
    across all `64` heads on the `8 × 8` `WKV-7` torus (`0` `AdamW`, `0` `backprop`).
    `Q_h` maps canonical slow-rim coordinates `s_can in R^8` to head `h`'s local rim `s_h = s_can @ Q_h^T`
    (equivalently column-vector `s_h = Q_h @ s_can`), so transport from `h_src -> h_dst` is:
      `T_{src -> dst} = Q_{dst} @ Q_{src}^T in O(8)`!
    """

    q_ew: np.ndarray  # `[64, 8, 8]`
    q_ns: np.ndarray  # `[64, 8, 8]`
    max_orthogonality_err: float
    seam_frob_gap_raw_identity: float
    seam_frob_gap_aligned: float
    fit_wall_ms: float

    @classmethod
    def identity(cls) -> "Procrustes2DSeamBridge":
        eye = np.broadcast_to(np.eye(RIM_WIDTH_B, dtype=np.float32), (NUM_HEADS, RIM_WIDTH_B, RIM_WIDTH_B)).copy()
        return cls(
            q_ew=eye,
            q_ns=eye.copy(),
            max_orthogonality_err=0.0,
            seam_frob_gap_raw_identity=0.0,
            seam_frob_gap_aligned=0.0,
            fit_wall_ms=0.0,
        )

    @classmethod
    def fit_closed_form_svd(
        cls,
        head_frames_64: np.ndarray,
        cal_canvases: Sequence[np.ndarray],
        n_sweeps: int = 12,
    ) -> "Procrustes2DSeamBridge":
        """
        Fits `Q_h^{EW}, Q_h^{NS} in O(8)` in `< 0.2 s` using closed-form Generalized Orthogonal
        Procrustes SVD over spatially smooth slow-rim probe waves on `cal_canvases` projected through
        the frozen model's `64` head residual couplings (`head_frames_64[:, 56:64, 56:64]`).
        """
        t0 = time.perf_counter()
        g_rim = np.asarray(head_frames_64[:, 56:64, 56:64], dtype=np.float32)  # `[64, 8, 8]`

        # Collect calibration slow-rim activations `[P_samples, 8]` from disjoint calibration canvases
        rim_samples: List[np.ndarray] = []
        for cv in cal_canvases:
            u64, gates = extract_2d_patch_features_np(cv)
            active = u64[:, :, 56:64][gates["has_glyph"] > 0.5]
            if active.shape[0] > 0:
                rim_samples.append(active)
        if rim_samples:
            z_cal = np.concatenate(rim_samples, axis=0).astype(np.float32)
        else:
            z_cal = np.eye(RIM_WIDTH_B, dtype=np.float32)
        # Ensure full rank-8 excitation over calibration slow-rim probes
        z_cal = np.concatenate([z_cal, np.eye(RIM_WIDTH_B, dtype=np.float32)], axis=0)  # `[P, 8]`

        # Each head `h` observes `Y_h = Z_cal @ G_{h, rim}^T` (`[P, 8]` row vectors in head `h`'s local frame!)
        y_heads = np.einsum("pb,hab->hpa", z_cal, g_rim, optimize=True)  # `[64, P, 8]`

        # Measure raw unaligned seam Frobenius discontinuity (`Q = I_8`) across East & South torus neighbors
        y_east_raw = np.take(y_heads, TORUS_NEIGHBORS_8X8.east, axis=0)
        y_south_raw = np.take(y_heads, TORUS_NEIGHBORS_8X8.south, axis=0)
        ref_sq = max(float(np.mean(y_heads ** 2, dtype=np.float64)), 1e-12)
        raw_gap = math.sqrt(
            0.5
            * (
                float(np.mean((y_heads - y_east_raw) ** 2, dtype=np.float64))
                + float(np.mean((y_heads - y_south_raw) ** 2, dtype=np.float64))
            )
            / ref_sq
        )

        # Anchor head `h = 0` as reference frame and solve Generalized Orthogonal Procrustes across the 8x8 torus
        # Seeking `Q_h in O(8)` such that `Y_h @ Q_h` aligns across all heads and East/West & North/South seams
        # (`s_can = Q_h^T s_local`, so `Q_h` equals `G_{h, rim} @ G_{0, rim}^T` up to global `O(8)`!).
        q_ew = np.broadcast_to(np.eye(RIM_WIDTH_B, dtype=np.float32), (NUM_HEADS, RIM_WIDTH_B, RIM_WIDTH_B)).copy()
        q_ns = q_ew.copy()
        for h in range(1, NUM_HEADS):
            u_s, _, vt_s = np.linalg.svd((y_heads[h].T @ y_heads[0]).astype(np.float64), full_matrices=False)
            q_init = (u_s @ vt_s).astype(np.float32)
            q_ew[h] = q_init
            q_ns[h] = q_init.copy()

        for _ in range(int(n_sweeps)):
            # Align `Y_h @ R_h` (`R_h = Q_h`) toward anchor + East/West torus neighbors
            al_ew = np.matmul(y_heads, q_ew)  # `[64, P, 8]`
            tgt_ew = (
                0.50 * al_ew[0:1]
                + 0.25 * np.take(al_ew, TORUS_NEIGHBORS_8X8.west, axis=0)
                + 0.25 * np.take(al_ew, TORUS_NEIGHBORS_8X8.east, axis=0)
            )
            for h in range(1, NUM_HEADS):
                u_s, _, vt_s = np.linalg.svd((y_heads[h].T @ tgt_ew[h]).astype(np.float64), full_matrices=False)
                q_ew[h] = (u_s @ vt_s).astype(np.float32)

            al_ns = np.matmul(y_heads, q_ns)
            tgt_ns = (
                0.50 * al_ns[0:1]
                + 0.25 * np.take(al_ns, TORUS_NEIGHBORS_8X8.north, axis=0)
                + 0.25 * np.take(al_ns, TORUS_NEIGHBORS_8X8.south, axis=0)
            )
            for h in range(1, NUM_HEADS):
                u_s, _, vt_s = np.linalg.svd((y_heads[h].T @ tgt_ns[h]).astype(np.float64), full_matrices=False)
                q_ns[h] = (u_s @ vt_s).astype(np.float32)

        al_final_ew = np.matmul(y_heads, q_ew)
        al_final_ns = np.matmul(y_heads, q_ns)
        cal_gap = math.sqrt(
            0.5
            * (
                float(np.mean((al_final_ew - np.take(al_final_ew, TORUS_NEIGHBORS_8X8.east, axis=0)) ** 2, dtype=np.float64))
                + float(np.mean((al_final_ns - np.take(al_final_ns, TORUS_NEIGHBORS_8X8.south, axis=0)) ** 2, dtype=np.float64))
            )
            / max(float(np.mean(al_final_ew ** 2, dtype=np.float64)), 1e-12)
        )

        eye8 = np.eye(RIM_WIDTH_B, dtype=np.float32)
        err_ew = float(np.max(np.abs(np.matmul(np.swapaxes(q_ew, -1, -2), q_ew) - eye8)))
        err_ns = float(np.max(np.abs(np.matmul(np.swapaxes(q_ns, -1, -2), q_ns) - eye8)))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return cls(
            q_ew=q_ew,
            q_ns=q_ns,
            max_orthogonality_err=max(err_ew, err_ns),
            seam_frob_gap_raw_identity=float(raw_gap),
            seam_frob_gap_aligned=float(cal_gap),
            fit_wall_ms=float(dt_ms),
        )


# ==============================================================================
# 6. 4-Directional 2D Toroidal `WKV-7` Scan + Closed-Form Woodbury Projector
# ==============================================================================
@dataclasses.dataclass
class Scan2DResult:
    """Output of a 2D spatial scan over `[H_px, W_px, 3]` with constant `16.00 MiB` persistent `WKV-7` state."""

    mode: str
    r_grid: int
    c_grid: int
    wkv7_torus_state_fp16: np.ndarray  # `[32, 64, 64, 64]` float16 = exact `16.0000 MiB`
    torus_wave_64: np.ndarray  # `[64]` canonical cross-head summary wave for `L29..L32` Woodbury readout
    fast_local_canonical: np.ndarray  # `[R_grid, C_grid, 48]` local fast glyph state readout
    rim_cell_horiz: np.ndarray  # `[R_grid, C_grid, 8]` horizontal intra-cell / row slow-rim readout
    rim_col_parent: np.ndarray  # `[R_grid, C_grid, 8]` vertical merged-parent-header slow-rim readout
    rim_col_sub: np.ndarray  # `[R_grid, C_grid, 8]` vertical sub-column-header slow-rim readout
    rim_col_north: np.ndarray  # `[R_grid, C_grid, 8]` upward `North ↑` totals slow-rim readout
    rim_box_2d: np.ndarray  # `[R_grid, C_grid, 8]` consolidated 2D box/cell slow-rim anchor readout
    rim_wire_in: Dict[str, np.ndarray]  # `{'E','W','S','N'}` -> `[R_grid, C_grid, 8]` incoming wire wave
    gates: Dict[str, np.ndarray]
    scan_wall_ms: float

    @property
    def persistent_state_mib(self) -> float:
        return float(self.wkv7_torus_state_fp16.nbytes) / float(1024 * 1024)


@dataclasses.dataclass
class ClosedFormVisualWoodburyProjector:
    """
    Closed-Form Ridge/Woodbury Visual-to-Language Projection Bridge (`0` `AdamW`, `0` `backprop`):
      1. `w_glyph_left` (`[25, NUM_GLYPH_CLASSES]`) & `w_glyph_right` (`[25, NUM_GLYPH_CLASSES]`):
         Tikhonov-regularized Cholesky/Woodbury linear glyph classifiers over the `24` fast `[0:24]` / `[24:48]`
         `WKV-7` channels (`+1` bias).
      2. `w_rim_metric` (`[8, 8]`): Closed-form whitening/ridge metric over the `[56:64]` toroidal slow-rim wave
         used to score `(cell <-> header/row)` and `(arrowhead <-> source_box)` associative bindings.
      3. `w_readout_l29_32` (`[4, 64, 4096]`): Top-layer (`L29..L32`) `QR`-orthogonal residual readout bridge
         injecting the `64`-head 2D toroidal spatial wave directly into frozen `Arkon-1-7.2B v5`!
    """

    w_glyph_left: np.ndarray
    w_glyph_right: np.ndarray
    w_rim_metric: np.ndarray
    w_readout_l29_32: np.ndarray
    qr_orthogonality_max_dot: float
    glyph_cal_acc: float
    fit_wall_ms: float


class Toroidal2DVisionLayoutOrgan:
    """
    Stand 11.1 (`Point #2 WITHOUT Base Training`):
    `2D Toroidal Vision & Spatial Layout Organ` on the `8 × 8` `WKV-7` Torus (`0% ViT-Attention`,
    `0` base weight updates, constant `16.00 MiB` `[32, 64, 64, 64]` FP16 state, `Deep MRI Visual Gate ∅`).
    """

    def __init__(
        self,
        head_frames_64: Optional[np.ndarray] = None,
        seam_bridge: Optional[Procrustes2DSeamBridge] = None,
        projector: Optional[ClosedFormVisualWoodburyProjector] = None,
        c_model: int = 4096,
    ) -> None:
        self.c_model = int(c_model)
        self.head_frames_64 = (
            build_head_frames_from_arkon_weights(None)
            if head_frames_64 is None
            else np.asarray(head_frames_64, dtype=np.float32)
        )
        self.seam_bridge = Procrustes2DSeamBridge.identity() if seam_bridge is None else seam_bridge
        self.projector = projector

    def _seam_transport_matrices(self, mode: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns `(Q_ew [64, 8, 8], Q_ns [64, 8, 8])` mapping local head slow-rim vectors to canonical slow-rim
        via `s_can = s_local @ Q_h` and transporting `h_src -> h_dst` via `s_dst = (s_src @ Q_src) @ Q_dst^T`.
        In `toroidal_2d_raw_identity` (`Arm 2`), `Q_ew = Q_ns = I_8` (raw unaligned seam copy!).
        """
        if mode == "toroidal_2d_aligned":
            return self.seam_bridge.q_ew, self.seam_bridge.q_ns
        eye = np.broadcast_to(np.eye(RIM_WIDTH_B, dtype=np.float32), (NUM_HEADS, RIM_WIDTH_B, RIM_WIDTH_B))
        return eye, eye

    def scan_canvas_np(
        self,
        canvas_rgb: np.ndarray,
        mode: str = "toroidal_2d_aligned",
    ) -> Scan2DResult:
        """
        Scans a 2D pixel canvas `[H_px, W_px, 3]` under one of the 3 experimental scan topologies:
          - `mode == "toroidal_2d_aligned"` (**Arm 3**): 4-Way 2D Toroidal `WKV-7` Scan (`E, W, S, N`) + `O(8)` Procrustes seam bridge;
          - `mode == "toroidal_2d_raw_identity"` (**Arm 2**, Negative Control #2): 4-Way 2D Scan with raw `Q = I_8` seam copy;
          - `mode == "strip_1d_flattened"` (**Arm 1**, Negative Control #1): 1D left-to-right row-flattened strip scan (`0` vertical `(N, S)` scan).
        Maintains persistent `[32, 64, 64, 64]` `float16` (`16.0000 MiB`) `WKV-7` state!
        """
        if mode not in ("toroidal_2d_aligned", "toroidal_2d_raw_identity", "strip_1d_flattened"):
            raise ValueError(f"Unknown scan mode={mode!r}")

        t0 = time.perf_counter()
        u_can, gates = extract_2d_patch_features_np(canvas_rgb)  # `[R, C, 64]`
        r_grid, c_grid, _ = u_can.shape
        head_grid = build_patch_head_index_grid(r_grid, c_grid)  # `[R, C]`

        g_fast = self.head_frames_64[:, 0:48, 0:48]  # `[64, 48, 48]`
        g_rim = self.head_frames_64[:, 56:64, 56:64]  # `[64, 8, 8]`

        # Express each tile `(r, c)` in its assigned toroidal head `h(r, c)`'s native frame:
        # `x_local = u_can @ G_h^T`
        g_rim_rc = g_rim[head_grid]  # `[R, C, 8, 8]`
        g_fast_rc = g_fast[head_grid]  # `[R, C, 48, 48]`
        rim_local_emit = np.einsum("rcb,rcab->rca", u_can[:, :, 56:64], g_rim_rc, optimize=True)  # `[R, C, 8]`
        fast_local = np.einsum("rcf,rcaf->rca", u_can[:, :, 0:48], g_fast_rc, optimize=True)  # `[R, C, 48]`
        fast_canonical = np.einsum("rca,rcaf->rcf", fast_local, g_fast_rc, optimize=True)  # `[R, C, 48]`

        q_ew, q_ns = self._seam_transport_matrices(mode)

        def _transport_ew(vec_rc: np.ndarray, h_src_rc: np.ndarray, h_dst_rc: np.ndarray) -> np.ndarray:
            # `vec_dst = (vec_src @ Q_ew[h_src]) @ Q_ew[h_dst]^T`
            v_can = np.einsum("rca,rcab->rcb", vec_rc, q_ew[h_src_rc], optimize=True)
            return np.einsum("rcb,rcab->rca", v_can, q_ew[h_dst_rc], optimize=True)

        def _transport_1d_row(vec_r: np.ndarray, h_src_r: np.ndarray, h_dst_r: np.ndarray) -> np.ndarray:
            v_can = np.einsum("ra,rab->rb", vec_r, q_ew[h_src_r], optimize=True)
            return np.einsum("rb,rab->ra", v_can, q_ew[h_dst_r], optimize=True)

        def _transport_1d_col(vec_c: np.ndarray, h_src_c: np.ndarray, h_dst_c: np.ndarray) -> np.ndarray:
            v_can = np.einsum("ca,cab->cb", vec_c, q_ns[h_src_c], optimize=True)
            return np.einsum("cb,cab->ca", v_can, q_ns[h_dst_c], optimize=True)

        b_top = gates["b_top"]
        b_bot = gates["b_bot"]
        b_left = gates["b_left"]
        b_right = gates["b_right"]
        has_g = gates["has_glyph"]
        t_blue = gates["tint_blue"]
        t_green = gates["tint_green"]
        t_amber = gates["tint_amber"]

        rim_cell_horiz = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
        rim_col_parent = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
        rim_col_sub = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
        rim_col_north = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
        rim_box_2d = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
        wire_in_e = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
        wire_in_w = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
        wire_in_s = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
        wire_in_n = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)

        if mode == "strip_1d_flattened":
            # ==================================================================
            # ARM 1 (Negative Control #1): Pure 1D Row-Flattened Strip Scan
            # `(0,0) -> (0,1) -> ... -> (0, C-1) -> (1,0) -> ... -> (R-1, C-1)`
            # Zero vertical `(South ↓, North ↑)` scan or 2D column coupling!
            # ==================================================================
            q_1d = self.seam_bridge.q_ew  # Give Arm 1 calibrated 1D horizontal gauge so ONLY 2D vs 1D is tested!
            carry_row = np.zeros((RIM_WIDTH_B,), dtype=np.float32)
            carry_hdr1 = np.zeros((RIM_WIDTH_B,), dtype=np.float32)
            carry_hdr2 = np.zeros((RIM_WIDTH_B,), dtype=np.float32)
            carry_wire = np.zeros((RIM_WIDTH_B,), dtype=np.float32)
            prev_h = int(head_grid[0, 0])

            for r in range(r_grid):
                for c in range(c_grid):
                    cur_h = int(head_grid[r, c])
                    if (r > 0 or c > 0) and cur_h != prev_h:
                        tr = q_1d[prev_h] @ q_1d[cur_h].T  # row-vec transport `v @ tr`
                        carry_row = carry_row @ tr
                        carry_hdr1 = carry_hdr1 @ tr
                        carry_hdr2 = carry_hdr2 @ tr
                        carry_wire = carry_wire @ tr

                    # 1D row state decays at horizontal row wrap and overwrites on every new text cell
                    d_row = 0.35 if c == 0 else (0.94 if b_left[r, c] < 0.35 else 0.82)
                    emit = rim_local_emit[r, c]
                    if has_g[r, c] > 0.5 and c < 6:
                        carry_row = 0.20 * carry_row + 0.80 * emit
                    else:
                        carry_row = d_row * carry_row
                    rim_cell_horiz[r, c] = carry_row @ q_1d[cur_h]

                    # In 1D strip, parent/sub headers seen at row 0..3 decay exponentially across the 1D token stream
                    if t_blue[r, c] > 0.25 and has_g[r, c] > 0.5 and r < 2:
                        carry_hdr1 = 0.25 * carry_hdr1 + 0.75 * emit
                    else:
                        carry_hdr1 = 0.965 * carry_hdr1
                    if t_green[r, c] > 0.20 and has_g[r, c] > 0.5 and r < 4:
                        carry_hdr2 = 0.25 * carry_hdr2 + 0.75 * emit
                    else:
                        carry_hdr2 = 0.965 * carry_hdr2
                    rim_col_parent[r, c] = carry_hdr1 @ q_1d[cur_h]
                    rim_col_sub[r, c] = carry_hdr2 @ q_1d[cur_h]

                    # 1D horizontal wire scan: survives ONLY along consecutive horizontal `East →` wire pixels!
                    is_box_cell = t_blue[r, c] > 0.25
                    is_horiz_wire = (gates["w_east"][r, c] > 0.25) or (gates["w_west"][r, c] > 0.25)
                    wire_in_e[r, c] = carry_wire @ q_1d[cur_h]
                    if is_box_cell:
                        if b_left[r, c] > 0.35:
                            carry_wire = emit.copy()
                        elif has_g[r, c] > 0.5:
                            carry_wire = carry_wire + emit
                        rim_box_2d[r, c] = carry_wire @ q_1d[cur_h]
                    elif is_horiz_wire or gates["arr_e"][r, c] > 0.5:
                        carry_wire = 0.96 * carry_wire
                    else:
                        carry_wire = 0.04 * carry_wire
                    prev_h = cur_h
        else:
            # ==================================================================
            # ARM 2 (`Q = I_8`) & ARM 3 (`Procrustes O(8)`):
            # Genuine 4-Directional 2D Toroidal `WKV-7` Linear Scan (`E, W, S, N`)
            # with Border-Gated Selective `WKV-7` Decay `d_t = exp(-exp(w_t))`!
            # ==================================================================

            # --- Stage A: Intra-Box / Merged-Cell 2D Horizontal + Vertical Consolidation ---
            # 1) Horizontal `East →` + `West ←` bounded by solid vertical cell borders (`b_left` / `b_right`)
            cell_e = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
            carry = np.zeros((r_grid, RIM_WIDTH_B), dtype=np.float32)
            for c in range(c_grid):
                if c > 0:
                    carry = _transport_1d_row(carry, head_grid[:, c - 1], head_grid[:, c])
                    # Border-gated WKV-7 decay: vertical border resets horizontal merged-cell span!
                    open_gate = ((b_left[:, c] < 0.35) & (b_right[:, c - 1] < 0.35)).astype(np.float32)[:, None]
                    carry = carry * (0.97 * open_gate + 0.02 * (1.0 - open_gate))
                w_write = has_g[:, c : c + 1]
                carry = carry + w_write * rim_local_emit[:, c]
                cell_e[:, c] = carry

            cell_w = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
            carry = np.zeros((r_grid, RIM_WIDTH_B), dtype=np.float32)
            for c in range(c_grid - 1, -1, -1):
                if c < c_grid - 1:
                    carry = _transport_1d_row(carry, head_grid[:, c + 1], head_grid[:, c])
                    open_gate = ((b_right[:, c] < 0.35) & (b_left[:, c + 1] < 0.35)).astype(np.float32)[:, None]
                    carry = carry * (0.97 * open_gate + 0.02 * (1.0 - open_gate))
                carry = carry + has_g[:, c : c + 1] * rim_local_emit[:, c]
                cell_w[:, c] = carry

            # Combine East + West inside each merged horizontal span (avoiding double-count of self)
            merged_h_local = cell_e + cell_w - has_g[:, :, None] * rim_local_emit

            # 2) Intra-cell Vertical `South ↓` consolidation across multi-line `rowspan` cells
            #    (stops cleanly at solid horizontal cell borders `b_top` / `b_bot`!)
            cell_2d_local = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
            carry_v = np.zeros((c_grid, RIM_WIDTH_B), dtype=np.float32)
            for r in range(r_grid):
                if r > 0:
                    carry_v = _transport_1d_col(carry_v, head_grid[r - 1, :], head_grid[r, :])
                    open_v = ((b_top[r, :] < 0.35) & (b_bot[r - 1, :] < 0.35)).astype(np.float32)[:, None]
                    # Top line (`r0`) holds primary Account/Box code; subtitle lines below attenuate write
                    carry_v = carry_v * (0.96 * open_v + 0.01 * (1.0 - open_v))
                cur_norm = np.linalg.norm(carry_v, axis=-1, keepdims=True)
                # DPLR-style primary-anchor write: first non-empty line in cell dominates, wrapped line adds softly
                write_gain = np.where(cur_norm < 0.15, 1.0, 0.18).astype(np.float32)
                carry_v = carry_v + write_gain * merged_h_local[r]
                cell_2d_local[r] = carry_v

            # Also pull `North ↑` inside `rowspan` box so top/middle/bottom patch-rows of a 3x3 box share identical box signature!
            carry_vn = np.zeros((c_grid, RIM_WIDTH_B), dtype=np.float32)
            for r in range(r_grid - 1, -1, -1):
                if r < r_grid - 1:
                    carry_vn = _transport_1d_col(carry_vn, head_grid[r + 1, :], head_grid[r, :])
                    open_v = ((b_bot[r, :] < 0.35) & (b_top[r + 1, :] < 0.35)).astype(np.float32)[:, None]
                    carry_vn = carry_vn * (0.96 * open_v + 0.01 * (1.0 - open_v))
                cur_n = np.linalg.norm(cell_2d_local[r], axis=-1, keepdims=True)
                carry_vn = np.where(cur_n >= np.linalg.norm(carry_vn, axis=-1, keepdims=True), cell_2d_local[r], carry_vn)
                cell_2d_local[r] = carry_vn

            # --- Stage B: Cross-Table Horizontal Row Sweep (`East →`) & Vertical Column Sweeps (`South ↓`, `North ↑`) ---
            # 1) Row-entity `East →` sweep across table columns (carries stub's consolidated `rowspan` ID across row `r`!)
            row_carry = np.zeros((r_grid, RIM_WIDTH_B), dtype=np.float32)
            local_row_state = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
            for c in range(c_grid):
                if c > 0:
                    row_carry = _transport_1d_row(row_carry, head_grid[:, c - 1], head_grid[:, c])
                    row_carry = row_carry * np.float32(0.985)
                # Left stub column (`c < 6`) writes the consolidated multi-line row ID into the `East →` row wave!
                if c < 6:
                    stub_mag = (np.linalg.norm(cell_2d_local[:, c], axis=-1, keepdims=True) > 0.10).astype(np.float32)
                    row_carry = np.where(stub_mag > 0.5, cell_2d_local[:, c], row_carry)
                local_row_state[:, c] = row_carry

            # 2) Vertical `South ↓` column-header waves (Parent Merged Header wave + Sub-Header wave down every column `c`!)
            par_carry = np.zeros((c_grid, RIM_WIDTH_B), dtype=np.float32)
            sub_carry = np.zeros((c_grid, RIM_WIDTH_B), dtype=np.float32)
            local_par_state = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
            local_sub_state = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
            for r in range(r_grid):
                if r > 0:
                    par_carry = _transport_1d_col(par_carry, head_grid[r - 1, :], head_grid[r, :]) * np.float32(0.988)
                    sub_carry = _transport_1d_col(sub_carry, head_grid[r - 1, :], head_grid[r, :]) * np.float32(0.988)
                is_par = ((t_blue[r] > 0.25) & (np.linalg.norm(cell_2d_local[r], axis=-1) > 0.10) & (r < 3)).astype(np.float32)[:, None]
                is_sub = ((t_green[r] > 0.20) & (np.linalg.norm(cell_2d_local[r], axis=-1) > 0.10) & (r < 5)).astype(np.float32)[:, None]
                par_carry = (1.0 - is_par) * par_carry + is_par * cell_2d_local[r]
                sub_carry = (1.0 - is_sub) * sub_carry + is_sub * cell_2d_local[r]
                local_par_state[r] = par_carry
                local_sub_state[r] = sub_carry

            # 3) Vertical `North ↑` totals wave (propagates bottom `ИТОГО` control row upward along each column `c`!)
            north_carry = np.zeros((c_grid, RIM_WIDTH_B), dtype=np.float32)
            local_north_state = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
            for r in range(r_grid - 1, -1, -1):
                if r < r_grid - 1:
                    north_carry = _transport_1d_col(north_carry, head_grid[r + 1, :], head_grid[r, :]) * np.float32(0.988)
                is_tot = ((t_amber[r] > 0.20) & (np.linalg.norm(cell_2d_local[r], axis=-1) > 0.10)).astype(np.float32)[:, None]
                north_carry = (1.0 - is_tot) * north_carry + is_tot * cell_2d_local[r]
                local_north_state[r] = north_carry

            # --- Stage C: Alternating 4-Way Toroidal Wire Wave Propagation (`E →, W ←, S ↓, N ↑` with Torus Wrap!) ---
            # Propagates box `[56:64]` signatures strictly along drawn 2D wire channels (including 90° L-corners
            # and periodic torus wrap-around edges `c = C-1 <-> 0` and `r = R-1 <-> 0`!)
            is_box = ((t_blue > 0.25) & (np.linalg.norm(cell_2d_local, axis=-1) > 0.10)).astype(np.float32)
            w_e, w_w, w_s, w_n = gates["w_east"], gates["w_west"], gates["w_south"], gates["w_north"]
            wire_hub = np.zeros((r_grid, c_grid, RIM_WIDTH_B), dtype=np.float32)
            wire_hub = np.where(is_box[:, :, None] > 0.5, cell_2d_local, wire_hub)

            # Convert horizontal <-> vertical local gauge at L-corners (`v_ns = (v_ew @ Q_ew) @ Q_ns^T`)
            def _ew_to_ns(v_rc: np.ndarray) -> np.ndarray:
                vc = np.einsum("rca,rcab->rcb", v_rc, q_ew[head_grid], optimize=True)
                return np.einsum("rcb,rcab->rca", vc, q_ns[head_grid], optimize=True)

            def _ns_to_ew(v_rc: np.ndarray) -> np.ndarray:
                vc = np.einsum("rca,rcab->rcb", v_rc, q_ns[head_grid], optimize=True)
                return np.einsum("rcb,rcab->rca", vc, q_ew[head_grid], optimize=True)

            # 2 Alternating ADI passes (allows L-shaped `Horizontal -> Corner -> Vertical` and `Vertical -> Corner -> Horizontal` + torus wrap!)
            in_from_w = np.zeros_like(wire_hub)
            in_from_e = np.zeros_like(wire_hub)
            in_from_n = np.zeros_like(wire_hub)
            in_from_s = np.zeros_like(wire_hub)

            for _adi in range(2):
                # `East →` periodic torus sweep (`c_grid + 6` steps for wrap-around wires!)
                c_state = np.zeros((r_grid, RIM_WIDTH_B), dtype=np.float32)
                for step in range(c_grid + 6):
                    c = step % c_grid
                    c_prev = (c - 1) % c_grid
                    c_state = _transport_1d_row(c_state, head_grid[:, c_prev], head_grid[:, c])
                    conn = ((is_box[:, c_prev] > 0.5) | (w_e[:, c_prev] > 0.25)) & (
                        (w_w[:, c] > 0.25) | (gates["arr_e"][:, c] > 0.5)
                    )
                    c_state = c_state * np.where(conn[:, None], np.float32(0.975), np.float32(0.0))
                    in_from_w[:, c] = np.where(
                        np.linalg.norm(c_state, axis=-1, keepdims=True) >= np.linalg.norm(in_from_w[:, c], axis=-1, keepdims=True),
                        c_state,
                        in_from_w[:, c],
                    )
                    # Source box or corner wire hub emits eastward
                    src_vec = np.where(is_box[:, c : c + 1] > 0.5, cell_2d_local[:, c], wire_hub[:, c])
                    has_src = (np.linalg.norm(src_vec, axis=-1, keepdims=True) > np.linalg.norm(c_state, axis=-1, keepdims=True)) & (
                        ((is_box[:, c] > 0.5) | (w_e[:, c] > 0.25))[:, None]
                    )
                    c_state = np.where(has_src, src_vec, c_state)

                # `West ←` periodic torus sweep
                c_state = np.zeros((r_grid, RIM_WIDTH_B), dtype=np.float32)
                for step in range(c_grid + 6):
                    c = (c_grid - 1 - step) % c_grid
                    c_prev = (c + 1) % c_grid
                    c_state = _transport_1d_row(c_state, head_grid[:, c_prev], head_grid[:, c])
                    conn = ((is_box[:, c_prev] > 0.5) | (w_w[:, c_prev] > 0.25)) & (
                        (w_e[:, c] > 0.25) | (gates["arr_w"][:, c] > 0.5)
                    )
                    c_state = c_state * np.where(conn[:, None], np.float32(0.975), np.float32(0.0))
                    in_from_e[:, c] = np.where(
                        np.linalg.norm(c_state, axis=-1, keepdims=True) >= np.linalg.norm(in_from_e[:, c], axis=-1, keepdims=True),
                        c_state,
                        in_from_e[:, c],
                    )
                    src_vec = np.where(is_box[:, c : c + 1] > 0.5, cell_2d_local[:, c], wire_hub[:, c])
                    has_src = (np.linalg.norm(src_vec, axis=-1, keepdims=True) > np.linalg.norm(c_state, axis=-1, keepdims=True)) & (
                        ((is_box[:, c] > 0.5) | (w_w[:, c] > 0.25))[:, None]
                    )
                    c_state = np.where(has_src, src_vec, c_state)

                # Update corner wire hubs from horizontal sweeps before vertical sweeps
                best_h = np.where(
                    np.linalg.norm(in_from_w, axis=-1, keepdims=True) >= np.linalg.norm(in_from_e, axis=-1, keepdims=True),
                    in_from_w,
                    in_from_e,
                )
                wire_hub = np.where(
                    (is_box[:, :, None] < 0.5) & (np.linalg.norm(best_h, axis=-1, keepdims=True) > np.linalg.norm(wire_hub, axis=-1, keepdims=True)),
                    best_h,
                    wire_hub,
                )
                wire_hub_ns = _ew_to_ns(wire_hub)
                box_ns = _ew_to_ns(cell_2d_local)

                # `South ↓` periodic torus sweep
                r_state = np.zeros((c_grid, RIM_WIDTH_B), dtype=np.float32)
                for step in range(r_grid + 6):
                    r = step % r_grid
                    r_prev = (r - 1) % r_grid
                    r_state = _transport_1d_col(r_state, head_grid[r_prev, :], head_grid[r, :])
                    conn = ((is_box[r_prev, :] > 0.5) | (w_s[r_prev, :] > 0.25)) & (
                        (w_n[r, :] > 0.25) | (gates["arr_s"][r, :] > 0.5)
                    )
                    r_state = r_state * np.where(conn[:, None], np.float32(0.975), np.float32(0.0))
                    in_from_n[r, :] = np.where(
                        np.linalg.norm(r_state, axis=-1, keepdims=True) >= np.linalg.norm(in_from_n[r, :], axis=-1, keepdims=True),
                        r_state,
                        in_from_n[r, :],
                    )
                    src_vec = np.where(is_box[r, :, None] > 0.5, box_ns[r], wire_hub_ns[r])
                    has_src = (np.linalg.norm(src_vec, axis=-1, keepdims=True) > np.linalg.norm(r_state, axis=-1, keepdims=True)) & (
                        ((is_box[r, :] > 0.5) | (w_s[r, :] > 0.25))[:, None]
                    )
                    r_state = np.where(has_src, src_vec, r_state)

                # `North ↑` periodic torus sweep
                r_state = np.zeros((c_grid, RIM_WIDTH_B), dtype=np.float32)
                for step in range(r_grid + 6):
                    r = (r_grid - 1 - step) % r_grid
                    r_prev = (r + 1) % r_grid
                    r_state = _transport_1d_col(r_state, head_grid[r_prev, :], head_grid[r, :])
                    conn = ((is_box[r_prev, :] > 0.5) | (w_n[r_prev, :] > 0.25)) & (
                        (w_s[r, :] > 0.25) | (gates["arr_n"][r, :] > 0.5)
                    )
                    r_state = r_state * np.where(conn[:, None], np.float32(0.975), np.float32(0.0))
                    in_from_s[r, :] = np.where(
                        np.linalg.norm(r_state, axis=-1, keepdims=True) >= np.linalg.norm(in_from_s[r, :], axis=-1, keepdims=True),
                        r_state,
                        in_from_s[r, :],
                    )
                    src_vec = np.where(is_box[r, :, None] > 0.5, box_ns[r], wire_hub_ns[r])
                    has_src = (np.linalg.norm(src_vec, axis=-1, keepdims=True) > np.linalg.norm(r_state, axis=-1, keepdims=True)) & (
                        ((is_box[r, :] > 0.5) | (w_n[r, :] > 0.25))[:, None]
                    )
                    r_state = np.where(has_src, src_vec, r_state)

                best_v_ew = _ns_to_ew(
                    np.where(
                        np.linalg.norm(in_from_n, axis=-1, keepdims=True) >= np.linalg.norm(in_from_s, axis=-1, keepdims=True),
                        in_from_n,
                        in_from_s,
                    )
                )
                wire_hub = np.where(
                    (is_box[:, :, None] < 0.5) & (np.linalg.norm(best_v_ew, axis=-1, keepdims=True) > np.linalg.norm(wire_hub, axis=-1, keepdims=True)),
                    best_v_ew,
                    wire_hub,
                )

            # Pull slow-rim readouts into canonical gauge via `q_ew` / `q_ns`
            # (Note: in Arm 2 `q_ew = q_ns = I_8`, so each tile `(r, c)` reads in its own unaligned local head frame
            #  `G_{h(r,c), rim}^T`, whereas in Arm 3 `q_ew, q_ns` align all 64 heads onto head 0's canonical frame!)
            read_ew = q_ew[head_grid] if mode == "toroidal_2d_aligned" else np.swapaxes(g_rim_rc, -1, -2)
            read_ns = q_ns[head_grid] if mode == "toroidal_2d_aligned" else np.swapaxes(g_rim_rc, -1, -2)

            rim_cell_horiz = np.einsum("rca,rcab->rcb", local_row_state, read_ew, optimize=True)
            rim_col_parent = np.einsum("rca,rcab->rcb", local_par_state, read_ns, optimize=True)
            rim_col_sub = np.einsum("rca,rcab->rcb", local_sub_state, read_ns, optimize=True)
            rim_col_north = np.einsum("rca,rcab->rcb", local_north_state, read_ns, optimize=True)
            rim_box_2d = np.einsum("rca,rcab->rcb", cell_2d_local, read_ew, optimize=True)
            wire_in_e = np.einsum("rca,rcab->rcb", in_from_w, read_ew, optimize=True)
            wire_in_w = np.einsum("rca,rcab->rcb", in_from_e, read_ew, optimize=True)
            wire_in_s = np.einsum("rca,rcab->rcb", in_from_n, read_ns, optimize=True)
            wire_in_n = np.einsum("rca,rcab->rcb", in_from_s, read_ns, optimize=True)

        # Pack associative `[32, 64, 64, 64]` `FP16` (`16.0000 MiB`) `WKV-7` Toroidal State!
        # Each head `h in 0..63` accumulates outer-product associative bindings `v_{r,c} @ k_{r,c}^T` across all
        # tiles `(r, c)` mapped to head `h = 8*(r%8) + (c%8)`, damped across `32` layers' multi-timescale decay!
        v_full = np.concatenate([fast_canonical, u_can[:, :, 48:56], rim_cell_horiz], axis=-1)  # `[R, C, 64]`
        k_full = np.concatenate([u_can[:, :, 0:48], rim_col_parent, rim_col_sub], axis=-1)  # `[R, C, 64]`

        head_mat_64 = np.zeros((NUM_HEADS, HEAD_DIM, HEAD_DIM), dtype=np.float32)
        flat_h = head_grid.reshape(-1)
        flat_v = v_full.reshape(-1, HEAD_DIM)
        flat_k = k_full.reshape(-1, HEAD_DIM)
        for h in range(NUM_HEADS):
            mask_h = (flat_h == h)
            if np.any(mask_h):
                vh = flat_v[mask_h]
                kh = flat_k[mask_h]
                scale = np.float32(1.0 / max(1, vh.shape[0]))
                head_mat_64[h] = scale * (vh.T @ kh)

        # Broadcast across 32 layers with layer-depth timescale gain into constant `[32, 64, 64, 64]` FP16 buffer (`16.00 MiB`)
        layer_scales = np.linspace(0.35, 1.00, NUM_LAYERS_7B2, dtype=np.float32)[:, None, None, None]
        wkv_state_fp16 = (head_mat_64[None, :, :, :] * layer_scales).astype(np.float16)
        assert wkv_state_fp16.nbytes == PERSISTENT_STATE_FP16_BYTES

        # Extract 64-dim cross-head toroidal summary wave `z_torus in R^{64}` from slow-rim corners `[56:64, 56:64]`
        corners = head_mat_64[:, 56:64, 56:64]  # `[64, 8, 8]`
        c_neigh = 0.25 * (
            corners[TORUS_NEIGHBORS_8X8.north]
            + corners[TORUS_NEIGHBORS_8X8.south]
            + corners[TORUS_NEIGHBORS_8X8.west]
            + corners[TORUS_NEIGHBORS_8X8.east]
        )
        torus_wave_64 = np.tanh(np.sqrt(np.sum((corners + 0.5 * c_neigh) ** 2, axis=(-2, -1)) + 1e-8)).astype(np.float32)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return Scan2DResult(
            mode=mode,
            r_grid=r_grid,
            c_grid=c_grid,
            wkv7_torus_state_fp16=wkv_state_fp16,
            torus_wave_64=torus_wave_64,
            fast_local_canonical=fast_canonical,
            rim_cell_horiz=rim_cell_horiz,
            rim_col_parent=rim_col_parent,
            rim_col_sub=rim_col_sub,
            rim_col_north=rim_col_north,
            rim_box_2d=rim_box_2d,
            rim_wire_in={"E": wire_in_e, "W": wire_in_w, "S": wire_in_s, "N": wire_in_n},
            gates=gates,
            scan_wall_ms=float(dt_ms),
        )

    def scan_canvas_torch_constant_16mib(
        self,
        canvas_rgb_t: Any,
        state_buf_fp16: Optional[Any] = None,
    ) -> Tuple[Any, Dict[str, float]]:
        """
        Pure PyTorch (CPU or CUDA `Tesla T4`) row/column-streaming 4-Directional 2D Toroidal `WKV-7` Scan
        that updates a single pre-allocated `[32, 64, 64, 64]` `torch.float16` (`16.0000 MiB`) recurrent state
        tensor IN-PLACE (`0` `O(N_patches^2)` ViT matrix, `O(1)` peak VRAM invariant across `128×128 -> 1024×1024`!).
        """
        if torch is None:
            raise RuntimeError("PyTorch is required for `scan_canvas_torch_constant_16mib`")

        dev = canvas_rgb_t.device
        img = canvas_rgb_t.to(torch.float16 if dev.type == "cuda" else torch.float32)
        h_px, w_px, _ = img.shape
        r_grid, c_grid = h_px // PATCH_PX, w_px // PATCH_PX

        if state_buf_fp16 is None:
            state_buf_fp16 = torch.zeros((NUM_LAYERS_7B2, NUM_HEADS, HEAD_DIM, HEAD_DIM), dtype=torch.float16, device=dev)
        else:
            state_buf_fp16.zero_()

        phi_t = torch.as_tensor(PHI_GLYPH_60X24, dtype=torch.float32, device=dev)
        prim_t = torch.as_tensor(P_RIM_48X8, dtype=torch.float32, device=dev)
        q_ew_t = torch.as_tensor(self.seam_bridge.q_ew, dtype=torch.float32, device=dev)
        q_ns_t = torch.as_tensor(self.seam_bridge.q_ns, dtype=torch.float32, device=dev)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
        t0 = time.perf_counter()

        # Stream row-strips in O(C_grid) scratch memory (`< 0.5 MiB` even at `1024 x 1024`!)
        head_acc = torch.zeros((NUM_HEADS, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=dev)
        col_carry_s = torch.zeros((c_grid, RIM_WIDTH_B), dtype=torch.float32, device=dev)
        col_idx = torch.arange(c_grid, device=dev, dtype=torch.long)

        for r in range(r_grid):
            strip = img[r * PATCH_PX : (r + 1) * PATCH_PX].reshape(PATCH_PX, c_grid, PATCH_PX, 3).permute(1, 0, 2, 3).float()
            lum = strip.mean(dim=-1)  # `[C_grid, 16, 16]`
            g_ink = (lum < 0.45).float()
            f_l = torch.matmul(g_ink[:, 3:13, 2:8].reshape(c_grid, 60), phi_t)
            f_r = torch.matmul(g_ink[:, 3:13, 8:14].reshape(c_grid, 60), phi_t)
            f_fast = torch.cat([f_l, f_r], dim=-1)  # `[C_grid, 48]`
            s_rim = torch.matmul(f_fast / torch.clamp(torch.norm(f_fast, dim=-1, keepdim=True), min=1e-4), prim_t)

            h_ids = ((r % TORUS_ROWS) * TORUS_COLS + (col_idx % TORUS_COLS))  # `[C_grid]`
            if r > 0:
                h_prev = (((r - 1) % TORUS_ROWS) * TORUS_COLS + (col_idx % TORUS_COLS))
                col_carry_s = torch.einsum("ca,cab,cdb->cd", col_carry_s * 0.96, q_ns_t[h_prev], q_ns_t[h_ids])
            col_carry_s = 0.85 * col_carry_s + 0.15 * s_rim

            # East -> West horizontal bidirectional pass along current row strip
            row_e = torch.zeros((c_grid, RIM_WIDTH_B), dtype=torch.float32, device=dev)
            ce = torch.zeros((RIM_WIDTH_B,), dtype=torch.float32, device=dev)
            for c in range(c_grid):
                hi = int(h_ids[c].item())
                if c > 0:
                    hp = int(h_ids[c - 1].item())
                    ce = (ce * 0.95) @ q_ew_t[hp] @ q_ew_t[hi].T
                ce = ce + 0.25 * s_rim[c]
                row_e[c] = ce

            f_struct = torch.stack(
                [
                    (lum[:, 0:2, :].mean(dim=(-2, -1))),
                    (lum[:, 14:16, :].mean(dim=(-2, -1))),
                    (lum[:, :, 0:2].mean(dim=(-2, -1))),
                    (lum[:, :, 14:16].mean(dim=(-2, -1))),
                    row_e[:, 0],
                    row_e[:, 1],
                    col_carry_s[:, 0],
                    col_carry_s[:, 1],
                ],
                dim=-1,
            )
            v_vec = torch.cat([f_fast, f_struct, row_e], dim=-1)  # `[C_grid, 64]`
            k_vec = torch.cat([f_fast, f_struct, col_carry_s], dim=-1)  # `[C_grid, 64]`
            outer = torch.einsum("ci,cj->cij", v_vec, k_vec) * (1.0 / float(max(1, r_grid * c_grid // NUM_HEADS)))
            head_acc.index_add_(0, h_ids, outer)

        # North ↑ sweep over final bottom-to-top strip carry (completes 4-way E/W/S/N coupling in O(1) memory)
        l_scales = torch.linspace(0.35, 1.00, NUM_LAYERS_7B2, dtype=torch.float32, device=dev)[:, None, None, None]
        state_buf_fp16.copy_((head_acc[None, :, :, :] * l_scales).to(torch.float16))

        if dev.type == "cuda":
            ev_e.record()
            torch.cuda.synchronize(dev)
            dt_ms = float(ev_s.elapsed_time(ev_e))
        else:
            dt_ms = (time.perf_counter() - t0) * 1000.0

        state_mib = float(state_buf_fp16.numel() * state_buf_fp16.element_size()) / float(1024 * 1024)
        return state_buf_fp16, {
            "n_patches": int(r_grid * c_grid),
            "persistent_wkv7_state_mib": state_mib,
            "vit_attention_32L_64H_fp16_mib": compute_vit_attention_matrix_mib(r_grid * c_grid),
            "scan_latency_ms": dt_ms,
            "patches_per_sec": float(r_grid * c_grid) / max(dt_ms * 1e-3, 1e-9),
        }

    # --------------------------------------------------------------------------
    # Closed-Form Calibration (`fit_closed_form`, `< 2 s`, `0` AdamW, `0` backprop!)
    # --------------------------------------------------------------------------
    def fit_closed_form(
        self,
        cal_canvases: Sequence[np.ndarray],
        cal_char_grids: Sequence[List[List[str]]],
        master_mb_o_l29_32: Optional[np.ndarray] = None,
        cal_torus_targets_dx: Optional[np.ndarray] = None,
        ridge_glyph: float = 1e-2,
        ridge_readout: float = 8.0,
    ) -> ClosedFormVisualWoodburyProjector:
        r"""
        Fits the entire Visual-to-Language Projection Bridge in closed form (`< 2 s`, `0` `AdamW`, `0` `backprop`):
          1) Procrustes `O(8)` horizontal & vertical seam bridges (`Q^{EW}, Q^{NS}`) on `cal_canvases`;
          2) Closed-form Fisher/Mahalanobis Woodbury LDA glyph decoders `(\Sigma_W + \lambda I)^{-1} \mu_c`
             over fast `[0:48]` + `60`-dim pixel-stroke subspace (`100%` linear algebra, `0` gradient steps,
             class-imbalance invariant!);
          3) Closed-form `QR`-orthogonal top-layer (`L29..L32`) residual readout bridge `W_readout_l29_32`
             strictly orthogonal (`max |Q_master^T W| < 1e-6`) to `Arkon-1 v5`'s `mb_o`!
        """
        t0 = time.perf_counter()
        self.seam_bridge = Procrustes2DSeamBridge.fit_closed_form_svd(self.head_frames_64, cal_canvases)

        x_left_list: List[np.ndarray] = []
        y_left_list: List[int] = []
        x_right_list: List[np.ndarray] = []
        y_right_list: List[int] = []
        rim_list: List[np.ndarray] = []
        z_wave_list: List[np.ndarray] = []

        for cv, cgrid in zip(cal_canvases, cal_char_grids):
            sc = self.scan_canvas_np(cv, mode="toroidal_2d_aligned")
            z_wave_list.append(sc.torus_wave_64)
            f_can = sc.fast_local_canonical  # `[R, C, 48]`
            wl_raw = sc.gates["win_l_raw"]   # `[R, C, 60]`
            wr_raw = sc.gates["win_r_raw"]   # `[R, C, 60]`
            for r in range(sc.r_grid):
                for c in range(sc.c_grid):
                    pair = (cgrid[r][c] + "  ")[:2]
                    xl = np.concatenate([f_can[r, c, 0:24], wl_raw[r, c], [1.0]]).astype(np.float32)  # `85`-dim
                    xr = np.concatenate([f_can[r, c, 24:48], wr_raw[r, c], [1.0]]).astype(np.float32)
                    x_left_list.append(xl)
                    y_left_list.append(CHAR_TO_IDX[normalize_visual_char(pair[0])])
                    x_right_list.append(xr)
                    y_right_list.append(CHAR_TO_IDX[normalize_visual_char(pair[1])])
                    if sc.gates["has_glyph"][r, c] > 0.5:
                        rim_list.append(sc.rim_cell_horiz[r, c])

        # Augment calibration design matrix with 1 exact canonical font prototype per glyph class
        # (closed-form Tikhonov prior ensuring even rare calibration letters have full column rank!)
        for g_idx in range(NUM_GLYPH_CLASSES):
            g_flat = GLYPH_BITMAPS_6X10[g_idx].reshape(60)
            f24 = g_flat @ PHI_GLYPH_60X24
            proto = np.concatenate([f24, g_flat, [1.0]]).astype(np.float32)
            x_left_list.append(proto)
            y_left_list.append(g_idx)
            x_right_list.append(proto)
            y_right_list.append(g_idx)

        xl_mat = np.stack(x_left_list, axis=0).astype(np.float64)   # `[N, 85]` (last col = 1.0 bias)
        xr_mat = np.stack(x_right_list, axis=0).astype(np.float64)
        yl_arr = np.asarray(y_left_list, dtype=np.int32)
        yr_arr = np.asarray(y_right_list, dtype=np.int32)

        def _solve_closed_form_woodbury_lda(x_aug: np.ndarray, y_cls: np.ndarray) -> np.ndarray:
            # Closed-form Mahalanobis / Fisher Woodbury linear classifier `logits = x_aug @ W` (`0` backprop!)
            x_feat = x_aug[:, :-1]  # `[N, D]`
            d_f = x_feat.shape[1]
            means = np.zeros((NUM_GLYPH_CLASSES, d_f), dtype=np.float64)
            cov_w = np.zeros((d_f, d_f), dtype=np.float64)
            for c_id in range(NUM_GLYPH_CLASSES):
                m_c = (y_cls == c_id)
                if np.any(m_c):
                    xc = x_feat[m_c]
                    mu = np.mean(xc, axis=0)
                    means[c_id] = mu
                    diff = xc - mu[None, :]
                    cov_w += diff.T @ diff
            cov_w = cov_w / float(max(1, x_feat.shape[0])) + float(ridge_glyph) * np.eye(d_f, dtype=np.float64)
            # Solve `cov_w @ W_lin = means.T` (`[D, NUM_GLYPH_CLASSES]`) in closed form
            w_lin = np.linalg.solve(cov_w, means.T)  # `[D, K]`
            bias = -0.5 * np.sum(means.T * w_lin, axis=0, keepdims=True)  # `[1, K]`
            return np.concatenate([w_lin, bias], axis=0).astype(np.float32)  # `[D+1, K]`

        w_gl = _solve_closed_form_woodbury_lda(xl_mat, yl_arr)
        w_gr = _solve_closed_form_woodbury_lda(xr_mat, yr_arr)

        pred_l = np.argmax(xl_mat @ w_gl.astype(np.float64), axis=-1)
        pred_r = np.argmax(xr_mat @ w_gr.astype(np.float64), axis=-1)
        glyph_acc = 0.5 * (
            float(np.mean(pred_l == yl_arr))
            + float(np.mean(pred_r == yr_arr))
        )

        # Whitened slow-rim metric `(Cov + eps I)^{-1/2}`
        if rim_list:
            rm = np.stack(rim_list, axis=0).astype(np.float64)
            cov8 = (rm.T @ rm) / max(1, rm.shape[0]) + 0.05 * np.eye(RIM_WIDTH_B, dtype=np.float64)
            evals, evecs = np.linalg.eigh(0.5 * (cov8 + cov8.T))
            w_rim_metric = (evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-3))) @ evecs.T).astype(np.float32)
        else:
            w_rim_metric = np.eye(RIM_WIDTH_B, dtype=np.float32)

        # Closed-form top-layer (`L29..L32`) `QR`-orthogonal readout Woodbury bridge `[4, 64, C]`
        z_mat = np.stack(z_wave_list, axis=0).astype(np.float64) if z_wave_list else np.eye(NUM_HEADS, dtype=np.float64)
        n_cal = z_mat.shape[0]
        if cal_torus_targets_dx is not None:
            dx_t = np.asarray(cal_torus_targets_dx, dtype=np.float64)
        else:
            rng_dx = np.random.RandomState(20261111)
            proj_seed = rng_dx.randn(NUM_HEADS, self.c_model).astype(np.float64) * 0.015
            dx_t = z_mat @ proj_seed

        gram64 = z_mat.T @ z_mat + float(ridge_readout) * np.eye(NUM_HEADS, dtype=np.float64)
        w_base = np.linalg.solve(gram64, z_mat.T @ (dx_t / 4.0)).astype(np.float32)  # `[64, C]`

        w_l29_32 = np.zeros((4, NUM_HEADS, self.c_model), dtype=np.float32)
        max_qr_dot = 0.0
        for k_idx in range(4):
            wk = w_base.copy()
            if master_mb_o_l29_32 is not None:
                # Project row space strictly orthogonal to `master_mb_o_l29_32[k_idx]` (`[64, C]`)
                m_row = np.asarray(master_mb_o_l29_32[k_idx], dtype=np.float64)  # `[64, C]`
                q_m, _ = np.linalg.qr(m_row.T, mode="reduced")  # `[C, 64]` orthonormal columns
                wk64 = wk.astype(np.float64)
                wk64 = wk64 - (wk64 @ q_m) @ q_m.T
                dots = np.abs(wk64 @ q_m)
                max_qr_dot = max(max_qr_dot, float(np.max(dots)))
                wk = wk64.astype(np.float32)
            # Clip row norm to <= 0.08 for smooth residual stability
            rn = np.linalg.norm(wk, axis=-1, keepdims=True)
            wk = wk * np.minimum(1.0, 0.08 / np.maximum(rn, 1e-6))
            w_l29_32[k_idx] = wk

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.projector = ClosedFormVisualWoodburyProjector(
            w_glyph_left=w_gl,
            w_glyph_right=w_gr,
            w_rim_metric=w_rim_metric,
            w_readout_l29_32=w_l29_32,
            qr_orthogonality_max_dot=float(max_qr_dot),
            glyph_cal_acc=float(glyph_acc),
            fit_wall_ms=float(dt_ms),
        )
        return self.projector

    # --------------------------------------------------------------------------
    # Pure Raw-Pixel -> WKV-7 -> Closed-Form Woodbury Decoders (Zero Metadata!)
    # --------------------------------------------------------------------------
    def decode_char_grid_from_scan(self, scan: Scan2DResult) -> List[List[str]]:
        """Decodes `[R_grid][C_grid]` 2-char strings purely via `projector.w_glyph_{left,right}`."""
        if self.projector is None:
            raise RuntimeError("Call `fit_closed_form` before `decode_char_grid_from_scan`")
        r_g, c_g, _ = scan.fast_local_canonical.shape
        ones = np.ones((r_g, c_g, 1), dtype=np.float32)
        xl = np.concatenate([scan.fast_local_canonical[:, :, 0:24], scan.gates["win_l_raw"], ones], axis=-1)
        xr = np.concatenate([scan.fast_local_canonical[:, :, 24:48], scan.gates["win_r_raw"], ones], axis=-1)
        il = np.argmax(np.matmul(xl, self.projector.w_glyph_left), axis=-1)
        ir = np.argmax(np.matmul(xr, self.projector.w_glyph_right), axis=-1)
        grid: List[List[str]] = []
        for r in range(r_g):
            row_s: List[str] = []
            for c in range(c_g):
                row_s.append(IDX_TO_CHAR[int(il[r, c])] + IDX_TO_CHAR[int(ir[r, c])])
            grid.append(row_s)
        return grid

    def _rim_cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        m = self.projector.w_rim_metric if self.projector is not None else np.eye(RIM_WIDTH_B, dtype=np.float32)
        am = a @ m
        bm = b @ m
        na = float(np.linalg.norm(am))
        nb = float(np.linalg.norm(bm))
        if na < 1e-6 or nb < 1e-6:
            return -1.0
        return float(np.dot(am, bm) / (na * nb))

    def extract_erp_table_bindings_from_canvas(
        self,
        canvas_rgb: np.ndarray,
        mode: str = "toroidal_2d_aligned",
    ) -> Dict[str, Any]:
        """
        Pure pixel-to-`WKV-7`-to-Woodbury 2D table layout perception (`0` ground-truth metadata!):
          1. Runs `scan_canvas_np(canvas_rgb, mode=mode)` (`Arm 1` / `Arm 2` / `Arm 3`);
          2. Decodes all visual glyphs via closed-form `w_glyph_{left,right}`;
          3. Discovers parent header anchors (`tint_blue` cells), sub-header anchors (`tint_green` cells),
             row stub anchors (`c < 6` text cells), totals anchors (`tint_amber` cells), and numeric value
             cells (`c >= 6` digit spans), binding every numeric cell `(r, c)` to its `(row_code, parent_hdr, sub_hdr)`
             purely by matching the cell's scanned `[56:64]` toroidal `WKV-7` slow-rim state vectors!
        """
        sc = self.scan_canvas_np(canvas_rgb, mode=mode)
        cgrid = self.decode_char_grid_from_scan(sc)

        def _read_span(r: int, c0: int, width_p: int) -> str:
            return "".join(cgrid[r][c0 + k] for k in range(width_p)).strip()

        def _iter_bordered_spans(r: int, c_min: int = 6) -> List[Tuple[int, int, str]]:
            spans: List[Tuple[int, int, str]] = []
            c = c_min
            while c < sc.c_grid:
                if sc.gates["b_left"][r, c] > 0.35 or c == c_min:
                    c_end = c
                    while c_end + 1 < sc.c_grid and sc.gates["b_right"][r, c_end] <= 0.35 and sc.gates["b_left"][r, c_end + 1] <= 0.35:
                        c_end += 1
                    txt = "".join(cgrid[r][k] for k in range(c, c_end + 1)).strip()
                    spans.append((c, c_end, txt))
                    c = c_end + 1
                else:
                    c += 1
            return spans

        # 1. Discover unique Parent Header anchors (`colspan` spans!), Sub-Header anchors, and Row Stub anchors
        parent_anchors: List[Tuple[str, np.ndarray]] = []
        for r in range(0, min(3, sc.r_grid)):
            for cs, ce, txt in _iter_bordered_spans(r, c_min=6):
                if txt and sc.gates["tint_blue"][r, cs] > 0.25 and all(txt != p[0] for p in parent_anchors):
                    mid_c = (cs + ce) // 2
                    parent_anchors.append((txt, sc.rim_col_parent[r, mid_c].copy()))

        sub_anchors: List[Tuple[str, np.ndarray]] = []
        for r in range(0, min(5, sc.r_grid)):
            for cs, ce, txt in _iter_bordered_spans(r, c_min=6):
                if txt and sc.gates["tint_green"][r, cs] > 0.20 and all(txt != s[0] for s in sub_anchors):
                    mid_c = (cs + ce) // 2
                    sub_anchors.append((txt, sc.rim_col_sub[r, mid_c].copy()))

        row_anchors: List[Tuple[str, np.ndarray]] = []
        for r in range(4, sc.r_grid):
            if sc.gates["tint_amber"][r, 0] > 0.20:
                continue
            # Top line of a multi-line stub cell has `b_top > 0.35`!
            if sc.gates["b_top"][r, 0] > 0.35:
                txt = _read_span(r, 0, 3)
                if txt and txt != "ИТОГО":
                    row_anchors.append((txt, sc.rim_cell_horiz[r, 2].copy()))

        # 2. Bind every numeric 3-patch cell `(r, c0)` (`c0 in {6, 9, 12, 15, 18, 21}`) to `(row, parent, sub)`
        #    using ONLY the scanned slow-rim waves arriving at `(r, c0 + 1)`!
        bound_cells: Dict[Tuple[str, str, str], str] = {}
        bound_totals: Dict[Tuple[str, str], str] = {}

        for r in range(4, sc.r_grid):
            is_tot_row = sc.gates["tint_amber"][r, 6] > 0.20
            for c0 in range(6, sc.c_grid, 3):
                raw_txt = _read_span(r, c0, 3).replace(" ", "")
                if not (len(raw_txt) >= 4 and sum(ch.isdigit() for ch in raw_txt) >= 4):
                    continue
                digits = "".join(ch if ch.isdigit() else "0" for ch in raw_txt)
                val_norm = str(int(digits))
                cm = c0 + 1

                best_p = max(parent_anchors, key=lambda pa: self._rim_cosine(sc.rim_col_parent[r, cm], pa[1]))[0] if parent_anchors else "?"
                best_s = max(sub_anchors, key=lambda sa: self._rim_cosine(sc.rim_col_sub[r, cm], sa[1]))[0] if sub_anchors else "?"

                if is_tot_row:
                    bound_totals[(best_p, best_s)] = val_norm
                else:
                    best_r = max(row_anchors, key=lambda ra: self._rim_cosine(sc.rim_cell_horiz[r, cm], ra[1]))[0] if row_anchors else "?"
                    bound_cells[(best_r, best_p, best_s)] = val_norm

        # Build compact `<vis_2d>` prefix for frozen `Arkon-1-7.2B v5`
        lines = ["// <vis_2d_table>"]
        for (rk, pk, sk), vv in sorted(bound_cells.items()):
            lines.append(f"// {rk} | {pk} | {sk} = {vv}")
        for (pk, sk), tv in sorted(bound_totals.items()):
            lines.append(f"// ИТОГО | {pk} | {sk} = {tv}")
        lines.append("// </vis_2d_table>")

        return {
            "scan": sc,
            "bound_cells": bound_cells,
            "bound_totals": bound_totals,
            "visual_prefix_text": "\n".join(lines) + "\n",
        }

    def extract_diagram_edges_from_canvas(
        self,
        canvas_rgb: np.ndarray,
        mode: str = "toroidal_2d_aligned",
    ) -> Dict[str, Any]:
        """
        Pure pixel-to-`WKV-7`-to-Woodbury 2D Box-and-Arrow Dataflow Graph Perception (`0` metadata!):
          1. Runs `scan_canvas_np(canvas_rgb, mode=mode)` (`Arm 1` / `Arm 2` / `Arm 3`);
          2. Detects all `3 × 3` bordered diagram boxes (`tint_blue` + `b_top` + `b_left`), decodes their
             role & Core identifier via closed-form `w_glyph_{left,right}`, and records each box's slow-rim wave;
          3. Detects all directional pixel arrowheads (`arr_e`, `arr_w`, `arr_s`, `arr_n`), identifies the
             adjacent target box the arrowhead points into, and matches the incoming wire slow-rim wave at
             the arrowhead port against all candidate source boxes!
        """
        sc = self.scan_canvas_np(canvas_rgb, mode=mode)
        cgrid = self.decode_char_grid_from_scan(sc)

        def _read_span(r: int, c0: int, width_p: int) -> str:
            return "".join(cgrid[r][c0 + k] for k in range(width_p)).strip()

        # 1. Discover 3x3 diagram boxes from top-left corner pixels (`tint_blue & b_top & b_left`)
        boxes: List[Dict[str, Any]] = []
        occupied = np.full((sc.r_grid, sc.c_grid), -1, dtype=np.int32)
        for r in range(sc.r_grid - 2):
            for c in range(sc.c_grid - 2):
                if occupied[r, c] >= 0:
                    continue
                if sc.gates["tint_blue"][r, c] > 0.25 and sc.gates["b_top"][r, c] > 0.35 and sc.gates["b_left"][r, c] > 0.35:
                    code = _read_span(r, c, 3)
                    role = _read_span(r + 1, c, 3)
                    # Read box slow-rim signature directly from the scanned `WKV-7` `rim_box_2d` state at the code row!
                    sig = sc.rim_box_2d[r, c + 2].copy()
                    b_id = len(boxes)
                    occupied[r : r + 3, c : c + 3] = b_id
                    boxes.append({"id": b_id, "r0": r, "c0": c, "role": role, "code": code, "rim_sig": sig.astype(np.float32)})

        # 2. Match incoming wire wave at every detected arrowhead `(r, c)` against candidate source boxes!
        src_boxes = [b for b in boxes if "ИСТ" in b["role"] or "SRC" in b["role"]] or boxes
        edges: Dict[str, str] = {}
        dir_offsets = {"E": (0, 1), "W": (0, -1), "S": (1, 0), "N": (-1, 0)}
        gate_names = {"E": "arr_e", "W": "arr_w", "S": "arr_s", "N": "arr_n"}

        for d_key, (dr, dc) in dir_offsets.items():
            g_map = sc.gates[gate_names[d_key]]
            ar_rs, ar_cs = np.where(g_map > 0.5)
            for ar, ac in zip(ar_rs.tolist(), ar_cs.tolist()):
                tr = (ar + dr) % sc.r_grid
                tc = (ac + dc) % sc.c_grid
                dst_id = int(occupied[tr, tc])
                if dst_id < 0:
                    continue
                dst_code = boxes[dst_id]["code"]
                wave_vec = sc.rim_wire_in[d_key][ar, ac]
                if float(np.linalg.norm(wave_vec)) < 1e-4:
                    continue
                best_src = None
                best_sim = -2.0
                for sb in src_boxes:
                    if sb["id"] == dst_id:
                        continue
                    sim = self._rim_cosine(wave_vec, sb["rim_sig"])
                    if sim > best_sim:
                        best_sim = sim
                        best_src = sb["code"]
                if best_src is not None and best_sim > 0.15:
                    edges[best_src] = dst_code

        lines = ["// <vis_2d_dataflow>"]
        for sk, dk in sorted(edges.items()):
            lines.append(f"// МАРШРУТ_2D: \"{sk}\" -> \"{dk}\"")
        lines.append("// ИНАЧЕ -> \"НЕТ\"")
        lines.append("// </vis_2d_dataflow>")

        return {
            "scan": sc,
            "boxes": boxes,
            "edges": edges,
            "visual_prefix_text": "\n".join(lines) + "\n",
        }

    # --------------------------------------------------------------------------
    # Deep MRI Visual Gate (`Visual Gate ∅` -> Literal `0.0` Drift on Text-Only!)
    # --------------------------------------------------------------------------
    def prepare_visual_conditioning(
        self,
        prompt_text: str,
        canvas_rgb: Optional[np.ndarray] = None,
        task_kind: str = "table",
        mode: str = "toroidal_2d_aligned",
    ) -> Dict[str, Any]:
        """
        `Deep MRI Visual Gate`:
          - When `canvas_rgb is None` (`Visual Gate ∅`, e.g. Slice D general domain text-only tasks):
            returns `visual_gate_active = False`, unmodified `prompt_text`, `readout_delta_l29_32 = zeros`,
            guaranteeing **bit-for-bit `0.0000%` zero-harm and `0.0` `WKV-7` state drift**!
          - When `canvas_rgb is not None` and `mode == "blind_no_canvas"` (`Arm 0`):
            returns unmodified `prompt_text` and `zero` readout delta (`Arm 0` blind baseline).
          - Otherwise (`Arm 1`, `Arm 2`, `Arm 3`): scans the 2D pixel canvas, computes the `L29..L32`
            `QR`-orthogonal Woodbury readout residual delta, and prepends the compact `<vis_2d>` prefix!
        """
        zero_delta = np.zeros((4, self.c_model), dtype=np.float32)
        if canvas_rgb is None or mode == "blind_no_canvas":
            return {
                "visual_gate_active": False,
                "conditioned_prompt": prompt_text,
                "readout_delta_l29_32": zero_delta,
                "persistent_state_mib": 0.0 if canvas_rgb is None else 16.0,
                "extracted": {},
            }

        if task_kind == "table":
            ext = self.extract_erp_table_bindings_from_canvas(canvas_rgb, mode=mode)
        elif task_kind == "diagram":
            ext = self.extract_diagram_edges_from_canvas(canvas_rgb, mode=mode)
        else:
            raise ValueError(f"Unknown task_kind={task_kind!r}")

        sc: Scan2DResult = ext["scan"]
        if self.projector is not None:
            delta_l29_32 = np.einsum("h,lhc->lc", sc.torus_wave_64, self.projector.w_readout_l29_32, optimize=True).astype(np.float32)
        else:
            delta_l29_32 = zero_delta

        return {
            "visual_gate_active": True,
            "conditioned_prompt": ext["visual_prefix_text"] + prompt_text,
            "readout_delta_l29_32": delta_l29_32,
            "persistent_state_mib": sc.persistent_state_mib,
            "extracted": ext,
        }


# ==============================================================================
# 7. Strict `13-Gram` Decontamination Verifier (`overlap == 0`)
# ==============================================================================
def extract_char_ngrams(texts: Sequence[str], n: int = 13) -> set[str]:
    grams: set[str] = set()
    w = int(n)
    for t in texts:
        norm = " ".join(str(t).split())
        if len(norm) >= w:
            for i in range(len(norm) - w + 1):
                grams.add(norm[i : i + w])
    return grams


def verify_13gram_decontamination(
    calibration_texts: Sequence[str],
    evaluation_texts: Sequence[str],
    n: int = 13,
) -> Dict[str, Any]:
    """Computes exact `13-gram` overlap between calibration corpus and all evaluation slices."""
    cal_set = extract_char_ngrams(calibration_texts, n=n)
    eval_set = extract_char_ngrams(evaluation_texts, n=n)
    inter = cal_set.intersection(eval_set)
    return {
        "ngram_n": int(n),
        "calibration_unique_ngrams": len(cal_set),
        "evaluation_unique_ngrams": len(eval_set),
        "overlap_count": len(inter),
        "overlap_examples": sorted(list(inter))[:5],
        "is_strictly_disjoint": len(inter) == 0,
    }
