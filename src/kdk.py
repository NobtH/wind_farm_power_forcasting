import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

# -----------------------------
# Global style
# -----------------------------
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 300

fig, ax = plt.subplots(figsize=(16, 9))
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")

# -----------------------------
# Colors
# -----------------------------
colors = {
    "blue_fill": "#EAF4FF",
    "blue_edge": "#2B6CB0",
    "purple_fill": "#F2EBFF",
    "purple_edge": "#7A5AA6",
    "yellow_fill": "#FFF6CC",
    "yellow_edge": "#A07917",
    "green_fill": "#EAF8E8",
    "green_edge": "#4C9A4C",
    "gray_fill": "#FAFAFA",
    "gray_edge": "#666666",
    "dash": "#9AA3AD",
    "arrow": "#4B5563",
    "output_fill": "#E3F0FF",
    "output_edge": "#2C6CB0",
    "text": "#111111",
    "subtext": "#444444",
}

# -----------------------------
# Helper functions
# -----------------------------
def add_panel(x, y, w, h, title):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.18",
        linewidth=1.5,
        edgecolor=colors["dash"],
        facecolor="none",
        linestyle=(0, (5, 5))
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h - 0.22, title,
        ha="center", va="top",
        fontsize=20, fontweight="bold",
        color=colors["text"]
    )

def add_box(x, y, w, h, title, subtitle=None,
            fc="#FFFFFF", ec="#333333",
            title_size=13, subtitle_size=10,
            lw=1.5, ls="-", radius=0.12,
            title_weight="bold"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.025,rounding_size={radius}",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        linestyle=ls
    )
    ax.add_patch(box)

    if subtitle is None:
        ax.text(
            x + w / 2, y + h / 2, title,
            ha="center", va="center",
            fontsize=title_size,
            fontweight=title_weight,
            color=colors["text"],
            linespacing=1.15
        )
    else:
        ax.text(
            x + w / 2, y + h * 0.64, title,
            ha="center", va="center",
            fontsize=title_size,
            fontweight=title_weight,
            color=colors["text"],
            linespacing=1.15
        )
        ax.text(
            x + w / 2, y + h * 0.28, subtitle,
            ha="center", va="center",
            fontsize=subtitle_size,
            fontstyle="italic",
            color=colors["subtext"],
            linespacing=1.2
        )

def add_arrow(x1, y1, x2, y2, lw=1.8, ms=18):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        color=colors["arrow"],
        shrinkA=0,
        shrinkB=0,
        connectionstyle="arc3,rad=0"
    )
    ax.add_patch(arr)

def add_line(x1, y1, x2, y2, lw=1.8):
    ax.add_line(Line2D([x1, x2], [y1, y2], color=colors["arrow"], linewidth=lw))

# -----------------------------
# Panels
# -----------------------------
add_panel(0.35, 5.40, 15.30, 3.35, "Layer 1. Latent SoH estimation")
add_panel(0.35, 0.45, 15.30, 4.15, "Layer 2. Power forecasting")

# -----------------------------
# Layer 1 boxes
# -----------------------------
add_box(
    0.85, 6.90, 3.20, 0.95,
    "Historical\nweather",
    fc=colors["blue_fill"], ec=colors["blue_edge"],
    title_size=16, title_weight="normal"
)

add_box(
    0.85, 5.75, 3.20, 0.95,
    "Historical SCADA /\noperational data",
    fc=colors["blue_fill"], ec=colors["blue_edge"],
    title_size=16, title_weight="normal"
)

add_box(
    5.95, 6.00, 3.75, 1.55,
    "Residual-based\nSoH estimation",
    "symptom baselines,\nresidual stress,\nEWMA damage",
    fc=colors["purple_fill"], ec=colors["purple_edge"],
    title_size=16, subtitle_size=12
)

add_box(
    10.95, 6.00, 3.75, 1.55,
    "Latent SoH\nstate variables",
    "component stresses,\ndamage, SoH",
    fc=colors["yellow_fill"], ec=colors["yellow_edge"],
    title_size=16, subtitle_size=12
)

# -----------------------------
# Feature engineering
# -----------------------------
feature_x, feature_y, feature_w, feature_h = 0.60, 4.10, 3.60, 1.18
feature_top = feature_y + feature_h

add_box(
    feature_x, feature_y, feature_w, feature_h,
    "Feature engineering",
    "calendar, direction, rolling statistics,\nramps, power-curve residuals,\npeer features",
    fc=colors["gray_fill"], ec=colors["gray_edge"],
    title_size=14, subtitle_size=12
)

# -----------------------------
# Layer 2 input boxes
# -----------------------------
hist_x, hist_y, hist_w, hist_h = 1.10, 2.82, 2.75, 0.75
hist_top = hist_y + hist_h
hist_bottom = hist_y
hist_cx = hist_x + hist_w / 2

add_box(
    hist_x, hist_y, hist_w, hist_h,
    "Historical\nengineered features",
    fc=colors["blue_fill"], ec=colors["blue_edge"],
    title_size=12, title_weight="normal"
)

state_x, state_y, state_w, state_h = 4.75, 2.82, 2.45, 0.75
state_top = state_y + state_h
state_cx = state_x + state_w / 2

add_box(
    state_x, state_y, state_w, state_h,
    "Latent SoH\nstate variables",
    fc=colors["yellow_fill"], ec=colors["yellow_edge"],
    title_size=12, title_weight="normal"
)

fut_x, fut_y, fut_w, fut_h = 8.10, 2.82, 2.45, 0.75
fut_top = fut_y + fut_h
fut_cx = fut_x + fut_w / 2

add_box(
    fut_x, fut_y, fut_w, fut_h,
    "Future known\ncovariates",
    fc=colors["green_fill"], ec=colors["green_edge"],
    title_size=12, title_weight="normal"
)

# -----------------------------
# Second-layer model block
# -----------------------------
shift_down = 0.18

model_x, model_y, model_w, model_h = 3.35, 0.98 - shift_down, 7.05, 1.55
model_top = model_y + model_h
model_right = model_x + model_w

model_box = FancyBboxPatch(
    (model_x, model_y), model_w, model_h,
    boxstyle="round,pad=0.025,rounding_size=0.12",
    linewidth=1.5,
    edgecolor=colors["purple_edge"],
    facecolor=colors["purple_fill"]
)
ax.add_patch(model_box)

ax.text(
    model_x + model_w / 2, model_y + model_h - 0.18,
    "Second-layer power forecasting model",
    ha="center", va="top",
    fontsize=13, fontweight="bold",
    color=colors["text"]
)

inner_y = 1.18 - shift_down
inner_h = 0.55

add_box(
    3.65, inner_y, 1.35, inner_h,
    "Historical\nGRU",
    fc="#FFFFFF", ec=colors["purple_edge"],
    title_size=12, title_weight="normal",
    lw=1.2, ls=(0, (4, 3)), radius=0.08
)

add_box(
    5.25, inner_y, 1.25, inner_h,
    "State\nGRU",
    fc="#FFFFFF", ec=colors["purple_edge"],
    title_size=12, title_weight="normal",
    lw=1.2, ls=(0, (4, 3)), radius=0.08
)

add_box(
    6.80, inner_y, 1.35, inner_h,
    "Future\nMLP",
    fc="#FFFFFF", ec=colors["purple_edge"],
    title_size=12, title_weight="normal",
    lw=1.2, ls=(0, (4, 3)), radius=0.08
)

add_line(8.42, inner_y - 0.03, 8.42, inner_y + inner_h + 0.03, lw=1.2)

add_box(
    8.72, inner_y, 1.15, inner_h,
    "Fusion\nhead",
    fc="#E9DDFF", ec=colors["purple_edge"],
    title_size=12, title_weight="normal",
    lw=1.2, radius=0.08
)

# -----------------------------
# Output box
# -----------------------------
out_x, out_y, out_w, out_h = 11.75, 1.12 - shift_down, 3.00, 1.05
out_cy = out_y + out_h / 2

add_box(
    out_x, out_y, out_w, out_h,
    "Multi-horizon\npower forecasts",
    fc=colors["output_fill"], ec=colors["output_edge"],
    title_size=14, subtitle_size=10
)

# -----------------------------
# Arrows and connectors
# -----------------------------

# Inputs to residual-based SoH estimation


# Inputs to residual-based SoH estimation
add_arrow(4.09,7.38, 5.95, 7.00)
add_arrow(4.09,6.23, 5.95, 6.55)

# Residual-based SoH estimation to latent SoH state variables
add_arrow(9.72, 6.78, 10.95, 6.78)

# Historical SCADA / operational data down to feature engineering
add_line(2.45, 5.71, 2.45, 5.42)
add_arrow(2.45, 5.42, 2.45, 5.28)

# Feature engineering down to historical engineered features
add_line(2.40, 4.06, 2.40, 3.78)
add_arrow(2.40, 3.78, 2.40, 3.57)

# Layer 1 Latent SoH -> Layer 2 Latent SoH
add_line(12.825, 5.97, 12.825, 3.95)
add_line(12.825, 3.95, state_cx, 3.95)
add_arrow(state_cx, 3.95, state_cx, state_top)

# Historical engineered features -> model
# Historical engineered features -> model
hist_line_x = hist_cx - 0.12
hist_model_x = 4.05

vertical_top_y = hist_bottom - 0.03   # start closer to the box
elbow_y = 2.64                        # move the elbow upward

add_line(hist_line_x, vertical_top_y, hist_line_x, elbow_y)
add_line(hist_line_x, elbow_y, hist_model_x, elbow_y)
add_arrow(hist_model_x, elbow_y, hist_model_x, model_top)
arrow_start_drop = 0.04# try 0.06, 0.08, or 0.10

# Layer 2 latent SoH -> model
add_arrow(state_cx, state_y - arrow_start_drop, state_cx, model_top)

# Future known covariates -> model (vertical arrow down to model top)
add_arrow(fut_cx, fut_y - arrow_start_drop, fut_cx, model_top)

# Model -> output
add_arrow(model_right + 0.04, out_cy, out_x, out_cy)

# -----------------------------
# Save files
# -----------------------------
plt.tight_layout()
plt.savefig("figure1_two_layer_framework_final.png", dpi=700, bbox_inches="tight")
plt.savefig("figure1_two_layer_framework_final.pdf", bbox_inches="tight")
plt.savefig("figure1_two_layer_framework_final.svg", bbox_inches="tight")
# plt.show()