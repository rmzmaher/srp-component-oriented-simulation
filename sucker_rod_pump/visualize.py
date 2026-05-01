# -*- coding: utf-8 -*-
import numpy as np
from collections import deque
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation

from sucker_rod_pump.simulation import step_generator
from sucker_rod_pump.components import dt as SIM_DT

# ── colour palette ────────────────────────────────────────────
BG        = '#0d1117'
AX_BG     = '#161b22'
GRID      = '#21262d'
FG        = '#e6edf3'
FG_DIM    = '#8b949e'
BLUE      = '#388bfd'
BLUE_LT   = '#58a6ff'
BLUE_LT2  = '#79c0ff'
BLUE_DIM  = '#1f6feb'
ORANGE    = '#f78166'
ORANGE_LT = '#ffa657'
GREEN     = '#3fb950'
YELLOW    = '#d29922'
RED       = '#f85149'

# ── KPI thresholds ────────────────────────────────────────────
KPI_PEAK_LOAD   = (55.0, 60.0)   # green < 55, yellow 55-60, red > 60  kN
KPI_MIN_LOAD    = (25.0, 15.0)   # green > 25, yellow 15-25, red < 15  kN
KPI_FILLAGE     = (80.0, 60.0)   # green > 80, yellow 60-80, red < 60  %
KPI_EFFICIENCY  = (90.0, 75.0)   # green > 90, yellow 75-90, red < 75  %
KPI_VALVE_FAULT = (0.10, 0.15)   # green < 0.10, yellow 0.10-0.15, red > 0.15
KPI_FLUID_POUND = 5.0            # kN/s drop threshold

THEORETICAL_LOAD = 18.499        # kN  (abs(FR)/1000)
STROKE_AMP       = 1.05          # m   (A = 2.1/2)
BUFFER_LEN       = 200           # rolling window for sensor plots


def _style_ax(ax, title=None):
    """Apply dark theme to a single axes."""
    ax.set_facecolor(AX_BG)
    ax.tick_params(colors=FG_DIM, labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.grid(color=GRID, linewidth=0.5)
    if title:
        ax.set_title(title, color=FG_DIM, fontsize=8, pad=4)


def _color_for(value, hi_good, lo_good=None, higher_is_better=True):
    """Return GREEN/YELLOW/RED for a KPI value given two thresholds."""
    if higher_is_better:
        if value >= hi_good:
            return GREEN
        elif value >= lo_good:
            return YELLOW
        else:
            return RED
    else:
        if value < hi_good:
            return GREEN
        elif value < lo_good:
            return YELLOW
        else:
            return RED


def _build_figure():
    """
    Create and return the dashboard figure and all axes.
    Returns (fig, axes_dict).
    """
    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    fig.suptitle('Sucker Rod Pump — Real-Time Simulation',
                 color=FG, fontsize=11, fontweight='bold', y=0.98)

    # outer: left column (40%) | right column (60%)
    outer = gridspec.GridSpec(1, 2, figure=fig,
                              left=0.05, right=0.97,
                              top=0.94, bottom=0.04,
                              wspace=0.08)

    # left column: schematic (top 55%) + dynacard (bottom 45%)
    left = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0],
        height_ratios=[55, 45], hspace=0.12)

    ax_pump = fig.add_subplot(left[0])
    ax_dyna = fig.add_subplot(left[1])

    # right column: sensors (top 65%) + KPI grid (bottom 35%)
    right = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1],
        height_ratios=[65, 35], hspace=0.12)

    # 5 sensor plots stacked, shared x
    sensor_gs = gridspec.GridSpecFromSubplotSpec(
        5, 1, subplot_spec=right[0], hspace=0.08)
    ax_sensors = [fig.add_subplot(sensor_gs[i]) for i in range(5)]
    for i in range(1, 5):
        ax_sensors[i].sharex(ax_sensors[0])

    # 2x3 KPI grid
    kpi_gs = gridspec.GridSpecFromSubplotSpec(
        2, 3, subplot_spec=right[1], hspace=0.35, wspace=0.25)
    ax_kpis = [[fig.add_subplot(kpi_gs[r, c]) for c in range(3)]
               for r in range(2)]

    # apply dark theme
    for ax in [ax_pump, ax_dyna] + ax_sensors:
        _style_ax(ax)

    for row in ax_kpis:
        for ax in row:
            ax.set_facecolor(AX_BG)
            for spine in ax.spines.values():
                spine.set_edgecolor(GRID)
            ax.set_xticks([])
            ax.set_yticks([])

    return fig, {
        'pump':    ax_pump,
        'dyna':    ax_dyna,
        'sensors': ax_sensors,
        'kpis':    ax_kpis,
    }


def _init_schematic(ax):
    """
    Industrial-style sucker rod pump cross-section, inspired by the classic
    Rod-Pump reference figure. Y-axis: 0 = surface (top), positive = depth.

    Anatomy drawn:
      - Light-blue tubing flanking the full pump zone
      - White barrel (pump chamber) between tubing walls
      - Tan polished rod and rod coupling (rigid geometry that moves with the string)
      - Tan plunger body sliding inside barrel (seal-rings top and bottom)
      - Travelling valve (TV): grey ball + red seat in plunger neck
      - Standing valve (SV): grey ball + green seat cage at barrel bottom
      - Red fluid-flow arrows — direction flips with stroke
    """
    # ── industrial steel palette (desaturated, technical) ────────
    STEEL_LT  = '#b8bdc4'   # rod / plunger body (light steel)
    STEEL_MD  = '#6c737d'   # steel edges / details
    STEEL_DK  = '#3d434b'   # dark steel outlines
    TUBING_FC = '#5c6168'   # tubing (dark machined steel)
    TUBING_E  = '#2a2e34'
    BARREL_FC = '#d9dde2'   # barrel inner wall (polished chrome)
    BARREL_E  = '#7f858e'
    SEAT_FC   = '#9aa3ab'   # valve seat (neutral steel)
    SEAT_E    = '#4a5058'
    BALL_FC   = '#2c3036'   # valve ball (dark)
    BALL_EDGE = '#14171a'
    BALL_HL   = '#9aa3ab'   # ball highlight
    OPEN_CLR  = '#5b9dbf'   # open state indicator (steel blue)
    CLOSED_CLR= '#a04747'   # closed state indicator (rust red)
    FLUID_CLR = '#3b7da1'   # fluid column (subdued blue)
    ARROW_CLR = '#d0d5db'   # fluid-flow arrow (light)

    # ── geometry (technical, proportional) ────────────────────────
    DEPTH      = 3.5
    ROD_W      = 0.045     # polished rod (narrow)
    COUP_W     = 0.085     # rod coupling — only ~2x rod
    COUP_H     = 0.08
    TUB_OW     = 0.40      # tubing outer half-width
    TUB_IW     = 0.34      # tubing inner
    BARREL_W   = 0.22      # barrel inner half-width (narrower, like real pumps)
    BARREL_TOP = 1.90      # barrel top depth
    BARREL_H   = 1.40      # barrel length (longer for visible plunger travel)
    PLUNGER_W  = BARREL_W * 0.90
    PLUNGER_H  = 0.32
    BALL_R     = 0.048
    SEAT_H     = 0.035
    barrel_bot = BARREL_TOP + BARREL_H

    ax.set_xlim(-0.52, 0.52)
    ax.set_ylim(DEPTH + 0.1, -0.30)
    ax.set_ylabel('Depth (relative, m)', color=FG_DIM, fontsize=6)
    ax.set_xticks([])
    ax.set_title('Sucker Rod Pump — Cross Section',
                 color=FG_DIM, fontsize=8, pad=4)
    ax.tick_params(axis='y', labelsize=6, colors=FG_DIM)

    # ── wellhead flange ────────────────────────────────────────────
    ax.axhline(0, color=STEEL_DK, linewidth=2, zorder=6)
    ax.text(0, -0.17, 'WELLHEAD', color=FG_DIM, fontsize=6,
            ha='center', va='top', fontweight='bold')

    # ── tubing (full depth, dark steel columns on each side) ─────
    for side in (-1, 1):
        x0 = side * TUB_IW
        x1 = side * TUB_OW
        left = min(x0, x1); w = abs(x1 - x0)
        ax.add_patch(mpatches.Rectangle(
            (left, 0.02), w, DEPTH - 0.02,
            facecolor=TUBING_FC, edgecolor=TUBING_E,
            linewidth=0.8, zorder=2))

    # ── pump barrel (polished inner chamber inside tubing) ────────
    # barrel outer casing (slightly darker shell)
    for side in (-1, 1):
        x0 = side * BARREL_W
        x1 = side * TUB_IW
        left = min(x0, x1); w = abs(x1 - x0)
        ax.add_patch(mpatches.Rectangle(
            (left, BARREL_TOP - 0.05), w, BARREL_H + 0.10,
            facecolor=STEEL_MD, edgecolor=BARREL_E,
            linewidth=0.6, zorder=3))
    # barrel inner chamber (chrome polish)
    ax.add_patch(mpatches.Rectangle(
        (-BARREL_W, BARREL_TOP - 0.05), 2 * BARREL_W, BARREL_H + 0.10,
        facecolor=BARREL_FC, edgecolor=BARREL_E, linewidth=1.0, zorder=3))

    # ── polished rod (animated length) ─────────────────────────────
    rod1 = mpatches.Rectangle(
        (-ROD_W, 0), 2 * ROD_W, 0.01,
        facecolor=STEEL_LT, edgecolor=STEEL_DK, linewidth=0.7, zorder=5)
    ax.add_patch(rod1)

    # ── rod coupling (compact hex-style at m1 depth) ──────────────
    coup = mpatches.Rectangle(
        (-COUP_W, 0), 2 * COUP_W, COUP_H,
        facecolor=STEEL_LT, edgecolor=STEEL_DK, linewidth=1.0, zorder=6)
    ax.add_patch(coup)

    # ── rod section between coupling and plunger (animated length) ─
    rod2 = mpatches.Rectangle(
        (-ROD_W, 0), 2 * ROD_W, 0.01,
        facecolor=STEEL_LT, edgecolor=STEEL_DK, linewidth=0.7, zorder=5)
    ax.add_patch(rod2)

    # ── plunger body (animated position inside barrel) ─────────────
    plunger = mpatches.Rectangle(
        (-PLUNGER_W, 0), 2 * PLUNGER_W, PLUNGER_H,
        facecolor=STEEL_LT, edgecolor=STEEL_DK, linewidth=1.0, zorder=7)
    ax.add_patch(plunger)

    # plunger seal rings (top and bottom dark bands) — animated Y
    seal_top = mpatches.Rectangle(
        (-PLUNGER_W, 0), 2 * PLUNGER_W, 0.018,
        facecolor=STEEL_DK, edgecolor='none', zorder=8)
    seal_bot = mpatches.Rectangle(
        (-PLUNGER_W, 0), 2 * PLUNGER_W, 0.018,
        facecolor=STEEL_DK, edgecolor='none', zorder=8)
    ax.add_patch(seal_top)
    ax.add_patch(seal_bot)

    # ── travelling valve — seat + ball inside plunger ─────────────
    tv_seat = mpatches.Rectangle(
        (-PLUNGER_W * 0.75, 0), 2 * PLUNGER_W * 0.75, SEAT_H,
        facecolor=SEAT_FC, edgecolor=SEAT_E, linewidth=0.6, zorder=9)
    ax.add_patch(tv_seat)
    # state indicator: thin coloured line below seat (red=closed, blue=open)
    tv_state = mpatches.Rectangle(
        (-PLUNGER_W * 0.75, 0), 2 * PLUNGER_W * 0.75, 0.012,
        facecolor=CLOSED_CLR, edgecolor='none', zorder=9)
    ax.add_patch(tv_state)
    tv_ball = mpatches.Circle(
        (0, 0), BALL_R,
        facecolor=BALL_FC, edgecolor=BALL_EDGE, linewidth=0.8, zorder=10)
    ax.add_patch(tv_ball)
    # specular highlight on ball
    tv_hl = mpatches.Circle(
        (0, 0), BALL_R * 0.30,
        facecolor=BALL_HL, edgecolor='none', alpha=0.55, zorder=11)
    ax.add_patch(tv_hl)
    tv_label = ax.text(TUB_OW + 0.02, 0, 'TV',
                       color=FG_DIM, fontsize=6,
                       ha='left', va='center', fontweight='bold')

    # ── standing valve — seat + ball at barrel bottom ─────────────
    sv_y = barrel_bot - SEAT_H - BALL_R * 1.4
    sv_state = mpatches.Rectangle(
        (-BARREL_W * 0.90, sv_y - 0.012), 2 * BARREL_W * 0.90, 0.012,
        facecolor=OPEN_CLR, edgecolor='none', zorder=3)
    ax.add_patch(sv_state)
    ax.add_patch(mpatches.Rectangle(
        (-BARREL_W * 0.90, sv_y), 2 * BARREL_W * 0.90, SEAT_H,
        facecolor=SEAT_FC, edgecolor=SEAT_E, linewidth=0.6, zorder=3))
    sv_ball = mpatches.Circle(
        (0, sv_y + SEAT_H + BALL_R * 0.1), BALL_R,
        facecolor=BALL_FC, edgecolor=BALL_EDGE, linewidth=0.8, zorder=5)
    ax.add_patch(sv_ball)
    sv_hl = mpatches.Circle(
        (0, sv_y + SEAT_H + BALL_R * 0.1), BALL_R * 0.30,
        facecolor=BALL_HL, edgecolor='none', alpha=0.55, zorder=6)
    ax.add_patch(sv_hl)
    ax.text(TUB_OW + 0.02, sv_y + SEAT_H + BALL_R * 0.1, 'SV',
            color=FG_DIM, fontsize=6,
            ha='left', va='center', fontweight='bold')

    # ── fluid flow arrows (one per valve; direction flips each stroke)
    tv_arrow = ax.annotate(
        '', xy=(0, 0), xytext=(0, 0),
        arrowprops=dict(arrowstyle='-|>', color=ARROW_CLR,
                        lw=1.5, mutation_scale=10, alpha=0.0),
        zorder=12)
    sv_arrow = ax.annotate(
        '', xy=(0, sv_y + SEAT_H), xytext=(0, barrel_bot - 0.01),
        arrowprops=dict(arrowstyle='-|>', color=ARROW_CLR,
                        lw=1.5, mutation_scale=10, alpha=0.0),
        zorder=6)

    # ── stroke direction label ─────────────────────────────────────
    stroke_txt = ax.text(
        0.50, 0.975, '', transform=ax.transAxes,
        color=FG_DIM, fontsize=7, va='top', ha='center',
        fontweight='bold')

    # store colour constants for update routine
    _palette = {
        'OPEN_CLR': OPEN_CLR, 'CLOSED_CLR': CLOSED_CLR,
    }

    return {
        'rod1': rod1, 'coup': coup, 'rod2': rod2,
        'plunger': plunger, 'seal_top': seal_top, 'seal_bot': seal_bot,
        'tv_seat': tv_seat, 'tv_state': tv_state,
        'tv_ball': tv_ball, 'tv_hl': tv_hl, 'tv_label': tv_label,
        'sv_state': sv_state, 'sv_ball': sv_ball, 'sv_hl': sv_hl,
        'tv_arrow': tv_arrow, 'sv_arrow': sv_arrow,
        'stroke_txt': stroke_txt,
        # geometry constants
        'DEPTH': DEPTH, 'ROD_W': ROD_W, 'COUP_W': COUP_W, 'COUP_H': COUP_H,
        'BARREL_W': BARREL_W, 'BARREL_TOP': BARREL_TOP, 'BARREL_H': BARREL_H,
        'BARREL_BOT': barrel_bot,
        'PLUNGER_W': PLUNGER_W, 'PLUNGER_H': PLUNGER_H,
        'BALL_R': BALL_R, 'SEAT_H': SEAT_H,
        'sv_y': sv_y,
        'OPEN_CLR': OPEN_CLR, 'CLOSED_CLR': CLOSED_CLR,
    }


def _update_schematic(handles, state, refs):
    """Update schematic patch positions from current simulation state."""
    s1, m2 = refs['s1'], refs['m2']

    DEPTH      = handles['DEPTH']
    ROD_W      = handles['ROD_W']
    COUP_W     = handles['COUP_W']
    COUP_H     = handles['COUP_H']
    BARREL_TOP = handles['BARREL_TOP']
    BARREL_BOT = handles['BARREL_BOT']
    PLUNGER_W  = handles['PLUNGER_W']
    PLUNGER_H  = handles['PLUNGER_H']
    BALL_R     = handles['BALL_R']
    SEAT_H     = handles['SEAT_H']

    x_m1 = float(state.get(s1.x2, 0.0))
    x_m2 = float(state.get(m2.x, 0.0))
    v_m2 = float(state.get(m2.v, 0.0))

    # map simulation coords → display depth.
    # Physics: x > 0 = plunger at top of stroke (shallower). x < 0 = bottom.
    # Display: depth 0 = wellhead (top of figure). Plunger should rise (depth
    # decrease) when v > 0 (upstroke). So depth = offset - x, not offset + x.
    depth1 = max(0.0, min(1.2 - x_m1, BARREL_TOP - COUP_H - 0.05))
    depth2 = max(depth1 + COUP_H + 0.05,
                 min(2.1 - x_m2, BARREL_BOT - PLUNGER_H - SEAT_H - BALL_R * 2.5))

    upstroke = v_m2 > 0

    # ── rod section 1 (surface → coupling) ────────────────────────
    handles['rod1'].set_xy((-ROD_W, 0))
    handles['rod1'].set_height(depth1)

    # ── coupling at m1 ─────────────────────────────────────────────
    handles['coup'].set_bounds(-COUP_W, depth1, 2 * COUP_W, COUP_H)

    # ── rod section 2 (coupling → plunger top) ────────────────────
    rod2_top = depth1 + COUP_H
    rod2_h   = max(0.01, depth2 - rod2_top)
    handles['rod2'].set_xy((-ROD_W, rod2_top))
    handles['rod2'].set_height(rod2_h)

    # ── plunger + seal rings ───────────────────────────────────────
    handles['plunger'].set_bounds(-PLUNGER_W, depth2, 2 * PLUNGER_W, PLUNGER_H)
    handles['seal_top'].set_xy((-PLUNGER_W, depth2 + 0.005))
    handles['seal_bot'].set_xy((-PLUNGER_W, depth2 + PLUNGER_H - 0.023))

    # ── travelling valve (TV) — inside plunger ────────────────────
    # Ball on seat = CLOSED, ball lifted = OPEN.
    # Upstroke: TV CLOSED (holds fluid column above plunger)
    # Downstroke: TV OPEN (fluid passes up through plunger)
    tv_seat_y = depth2 + PLUNGER_H * 0.55
    handles['tv_seat'].set_xy((-PLUNGER_W * 0.75, tv_seat_y))
    handles['tv_state'].set_xy((-PLUNGER_W * 0.75, tv_seat_y - 0.012))
    handles['tv_state'].set_facecolor(
        handles['CLOSED_CLR'] if upstroke else handles['OPEN_CLR'])
    if upstroke:
        ball_y = tv_seat_y + SEAT_H + BALL_R * 0.05
    else:
        ball_y = tv_seat_y + SEAT_H + BALL_R * 1.5
    handles['tv_ball'].center = (0.0, ball_y)
    handles['tv_hl'].center = (-BALL_R * 0.30, ball_y + BALL_R * 0.30)
    handles['tv_label'].set_position(
        (handles['tv_label'].get_position()[0], ball_y))

    # ── standing valve (SV) — at barrel bottom ────────────────────
    sv_y = handles['sv_y']
    handles['sv_state'].set_facecolor(
        handles['OPEN_CLR'] if upstroke else handles['CLOSED_CLR'])
    if upstroke:
        sv_ball_y = sv_y + SEAT_H + BALL_R * 1.4
    else:
        sv_ball_y = sv_y + SEAT_H + BALL_R * 0.05
    handles['sv_ball'].center = (0.0, sv_ball_y)
    handles['sv_hl'].center = (-BALL_R * 0.30, sv_ball_y + BALL_R * 0.30)

    # ── fluid-flow arrows (show direction during steady stroke) ───
    # TV arrow: visible only on downstroke (fluid moving up through plunger)
    tv_arrow = handles['tv_arrow']
    if not upstroke:
        # arrow from just below seat to just above ball
        tv_arrow.xy     = (0.0, tv_seat_y - 0.04)
        tv_arrow.xyann  = (0.0, tv_seat_y + SEAT_H + BALL_R * 2.4)
        tv_arrow.arrow_patch.set_alpha(0.85)
    else:
        tv_arrow.arrow_patch.set_alpha(0.0)

    # SV arrow: visible only on upstroke (reservoir fluid entering)
    sv_arrow = handles['sv_arrow']
    if upstroke:
        sv_arrow.xy     = (0.0, sv_y - 0.02)
        sv_arrow.xyann  = (0.0, BARREL_BOT - 0.02)
        sv_arrow.arrow_patch.set_alpha(0.85)
    else:
        sv_arrow.arrow_patch.set_alpha(0.0)

    # ── stroke label ───────────────────────────────────────────────
    handles['stroke_txt'].set_text(
        f'UPSTROKE (lifting fluid)' if upstroke
        else f'DOWNSTROKE (barrel refilling)')
    handles['stroke_txt'].set_color(BLUE_LT if upstroke else ORANGE)


def _init_dynacard(ax):
    """Create dynagraph card axes and return line handles + cycle buffers."""
    ax.set_xlabel('Position (m)', color=FG_DIM, fontsize=7)
    ax.set_ylabel('Load (kN)', color=FG_DIM, fontsize=7)
    ax.set_title('Dynagraph Card', color=FG_DIM, fontsize=8, pad=4)
    # Limits auto-scale once data arrives; set loose initial bounds
    ax.set_xlim(-2.0, 1.5)
    ax.set_ylim(-25, 70)

    prev_wh, = ax.plot([], [], color=BLUE, alpha=0.3, linewidth=1.0)
    prev_pl, = ax.plot([], [], color=ORANGE, alpha=0.3, linewidth=1.0)
    curr_wh, = ax.plot([], [], color=BLUE, linewidth=1.5, label='Wellhead')
    curr_pl, = ax.plot([], [], color=ORANGE, linewidth=1.5, label='Plunger')

    ax.legend(fontsize=6, facecolor=AX_BG, edgecolor=GRID,
              labelcolor=FG_DIM, loc='upper left')

    return {
        'prev_wh': prev_wh, 'prev_pl': prev_pl,
        'curr_wh': curr_wh, 'curr_pl': curr_pl,
        'cx_wh': [], 'cy_wh': [],
        'cx_pl': [], 'cy_pl': [],
        'last_x_sign': 0,
    }


def _update_dynacard(handles, state, refs):
    """
    Append one point to current-cycle traces.
    Detects cycle start (surface pos crosses 0 going positive) and
    rolls current -> previous.

    The plunger card is cleaned up to hide the tanh valve-switch artifact:
    samples inside the transition band (|v| < VEL_THRESH) are skipped, so
    the trace stays on the clean upstroke or downstroke plateau and draws
    a direct vertical segment at the stroke reversal.
    """
    s1, m2 = refs['s1'], refs['m2']
    fs = refs['fs']

    x_surf = float(state.get(s1.x1, 0.0))
    f_surf = float(state.get(s1.f1, 0.0)) / 1000.0
    x_pl   = float(state.get(m2.x, 0.0))
    v_pl   = float(state.get(m2.v, 0.0))

    # Downhole card reconstruction.
    # The raw state[m2.f2] signal is the tanh-smoothed valve force, which
    # oscillates numerically around stroke reversal. Real dynagraph tools
    # reconstruct a clean idealized plunger card from valve state:
    #   upstroke (v > 0): load = fluid column weight = |FR|/1000 kN
    #   downstroke (v < 0): load = 0 (travelling valve open, plunger unloaded)
    # Samples inside the velocity transition zone are skipped so the trace
    # draws a straight vertical segment at stroke reversal, giving the
    # classic rectangular card.
    VEL_THRESH = 0.10
    FR_KN = abs(-18499.0) / 1000.0   # fluid column weight in kN
    f_pl_ideal = None
    if v_pl > VEL_THRESH:
        f_pl_ideal = FR_KN
    elif v_pl < -VEL_THRESH:
        f_pl_ideal = 0.0

    sign = 1 if x_surf >= 0 else -1
    if handles['last_x_sign'] < 0 and sign >= 0 and len(handles['cx_wh']) > 5:
        handles['prev_wh'].set_data(handles['cx_wh'], handles['cy_wh'])
        handles['prev_pl'].set_data(handles['cx_pl'], handles['cy_pl'])
        handles['cx_wh'].clear()
        handles['cy_wh'].clear()
        handles['cx_pl'].clear()
        handles['cy_pl'].clear()
    handles['last_x_sign'] = sign

    handles['cx_wh'].append(x_surf)
    handles['cy_wh'].append(f_surf)

    if f_pl_ideal is not None:
        handles['cx_pl'].append(x_pl)
        handles['cy_pl'].append(f_pl_ideal)

    handles['curr_wh'].set_data(handles['cx_wh'], handles['cy_wh'])
    handles['curr_pl'].set_data(handles['cx_pl'], handles['cy_pl'])

    # auto-scale axes to fit both traces with padding
    all_x = handles['cx_wh'] + handles['cx_pl']
    all_y = handles['cy_wh'] + handles['cy_pl']
    if len(all_x) > 2:
        xpad = (max(all_x) - min(all_x)) * 0.08 or 0.1
        ypad = (max(all_y) - min(all_y)) * 0.10 or 1.0
        handles['curr_wh'].axes.set_xlim(min(all_x) - xpad, max(all_x) + xpad)
        handles['curr_wh'].axes.set_ylim(min(all_y) - ypad, max(all_y) + ypad)


_SENSOR_DEFS = [
    ('Surface Position', 'm',   BLUE_LT),
    ('Surface Load',     'kN',  BLUE_LT2),
    ('Plunger Position', 'm',   ORANGE),
    ('Plunger Load',     'kN',  ORANGE_LT),
    ('Plunger Velocity', 'm/s', GREEN),
]


def _init_sensors(axes):
    """Initialise 5 scrolling sensor plots. Returns list of dicts."""
    handles = []
    for i, (ax, (label, unit, color)) in enumerate(
            zip(axes, _SENSOR_DEFS)):
        buf_t = deque(maxlen=BUFFER_LEN)
        buf_v = deque(maxlen=BUFFER_LEN)
        line, = ax.plot([], [], color=color, linewidth=1.0)
        vline = ax.axvline(0, color='#f85149', linewidth=0.8,
                           linestyle='--', alpha=0.7)
        ax.set_ylabel(f'{label}\n({unit})', color=FG_DIM,
                      fontsize=6, labelpad=2)
        ax.tick_params(axis='x', labelbottom=(i == 4), labelsize=6)
        if i == 4:
            ax.set_xlabel('Time (s)', color=FG_DIM, fontsize=7)
        handles.append({
            'line': line, 'vline': vline,
            'buf_t': buf_t, 'buf_v': buf_v,
        })
    return handles


def _update_sensors(handles, t, state, refs):
    """Append one data point to each sensor buffer and redraw."""
    s1, m2 = refs['s1'], refs['m2']
    fs = refs['fs']

    values = [
        float(state.get(s1.x1, 0.0)),
        float(state.get(s1.f1, 0.0)) / 1000.0,
        float(state.get(m2.x, 0.0)),
        (-float(state.get(m2.f2, 0.0)) + fs[1]) / 1000.0,
        float(state.get(m2.v, 0.0)),
    ]

    for h, v in zip(handles, values):
        h['buf_t'].append(t)
        h['buf_v'].append(v)
        t_arr = list(h['buf_t'])
        v_arr = list(h['buf_v'])
        h['line'].set_data(t_arr, v_arr)
        if t_arr:
            h['line'].axes.set_xlim(t_arr[0], max(t_arr[-1], t_arr[0] + 1))
            vmin, vmax = min(v_arr), max(v_arr)
            pad = (vmax - vmin) * 0.1 or 0.5
            h['line'].axes.set_ylim(vmin - pad, vmax + pad)
            h['vline'].set_xdata([t_arr[-1], t_arr[-1]])


_KPI_LABELS = [
    ['Peak Load (kN)', 'Min Load (kN)', 'Fillage (%)'],
    ['Fluid Pound',    'Stroke Eff (%)', 'Valve Status'],
]


def _init_kpis(ax_kpis):
    """Draw empty KPI cells, return text handles for animation updates."""
    handles = []
    for r in range(2):
        row = []
        for c in range(3):
            ax = ax_kpis[r][c]
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.text(
                0.5, 0.88, _KPI_LABELS[r][c],
                transform=ax.transAxes, ha='center', va='top',
                color=FG_DIM, fontsize=6.5, fontweight='normal')
            value_txt = ax.text(
                0.5, 0.52, '--',
                transform=ax.transAxes, ha='center', va='center',
                color=FG, fontsize=14, fontweight='bold')
            badge_bg = mpatches.FancyBboxPatch(
                (0.15, 0.06), 0.70, 0.22,
                boxstyle='round,pad=0.02',
                transform=ax.transAxes,
                facecolor=GRID, edgecolor='none',
                clip_on=False)
            ax.add_patch(badge_bg)
            badge_txt = ax.text(
                0.5, 0.17, 'INIT',
                transform=ax.transAxes, ha='center', va='center',
                color=BG, fontsize=7, fontweight='bold')
            row.append({
                'value_txt': value_txt,
                'badge_bg':  badge_bg,
                'badge_txt': badge_txt,
            })
        handles.append(row)
    return handles


def _compute_kpis(cycle_wh_load, cycle_pl_load, cycle_pl_pos, cycle_pl_vel):
    """
    Compute 6 KPI values from one complete cycle of data.
    Returns list of (value_str, color, badge_str) in row-major order.
    """
    if any(len(lst) < 5 for lst in (cycle_wh_load, cycle_pl_load, cycle_pl_pos, cycle_pl_vel)):
        return [('--', GRID, 'WAIT')] * 6

    peak   = max(cycle_wh_load)
    mn     = min(cycle_wh_load)
    c_peak = _color_for(peak, KPI_PEAK_LOAD[0], KPI_PEAK_LOAD[1], higher_is_better=False)
    c_min  = _color_for(mn,   KPI_MIN_LOAD[0],  KPI_MIN_LOAD[1],  higher_is_better=True)

    pl_range = max(cycle_pl_load) - min(cycle_pl_load)
    fillage  = min(100.0, pl_range / THEORETICAL_LOAD * 100.0)
    c_fill   = _color_for(fillage, KPI_FILLAGE[0], KPI_FILLAGE[1], higher_is_better=True)

    # Fluid pound: sharp drop in plunger load rate during mid-upstroke.
    # Only compute rate between CONSECUTIVE upstroke samples (reset prev
    # whenever velocity leaves the upstroke zone) — this avoids the large
    # artificial spike produced by the tanh valve-switch at every reversal.
    VEL_THRESH = 0.05
    rates = []
    prev_load = None
    for ld, v in zip(cycle_pl_load, cycle_pl_vel):
        if v > VEL_THRESH:
            if prev_load is not None:
                rates.append((ld - prev_load) / SIM_DT)
            prev_load = ld
        else:
            prev_load = None   # reset: don't bridge across transition
    fp_detected = bool(rates) and min(rates) < -KPI_FLUID_POUND
    c_fp   = RED if fp_detected else GREEN
    fp_str = 'DETECTED' if fp_detected else 'CLEAR'

    pos_range = max(cycle_pl_pos) - min(cycle_pl_pos)
    eff      = min(100.0, pos_range / (2 * STROKE_AMP) * 100.0)
    c_eff    = _color_for(eff, KPI_EFFICIENCY[0], KPI_EFFICIENCY[1], higher_is_better=True)

    # Valve status: flatness of plunger load during STEADY UPSTROKE.
    # A healthy travelling valve holds a flat load = fluid column weight.
    # A leaking valve causes the load to droop. Exclude transition zone.
    # require positive load (fluid column on plunger) to exclude the snap transient
    up_steady = [ld for ld, v in zip(cycle_pl_load, cycle_pl_vel)
                 if v > VEL_THRESH and ld > 0]
    if len(up_steady) > 4:
        mean_up = sum(up_steady) / len(up_steady)
        std_up  = (sum((x - mean_up) ** 2 for x in up_steady) / len(up_steady)) ** 0.5
        ratio   = std_up / (abs(mean_up) + 1e-9)
        c_valve = _color_for(ratio, KPI_VALVE_FAULT[0], KPI_VALVE_FAULT[1],
                             higher_is_better=False)
        v_str   = 'FAULT' if ratio > KPI_VALVE_FAULT[1] else (
                  'CHECK' if ratio > KPI_VALVE_FAULT[0] else 'NORMAL')
    else:
        c_valve, v_str = GRID, 'WAIT'

    return [
        (f'{peak:.1f}',    c_peak, f'{peak:.1f}'),
        (f'{mn:.1f}',      c_min,  f'{mn:.1f}'),
        (f'{fillage:.0f}', c_fill, f'{fillage:.0f}%'),
        ('',               c_fp,   fp_str),
        (f'{eff:.0f}',     c_eff,  f'{eff:.0f}%'),
        ('',               c_valve, v_str),
    ]


def _update_kpis(handles, kpi_results):
    """Push computed KPI results into the text/badge artists."""
    flat = [handles[r][c] for r in range(2) for c in range(3)]
    for cell, (val_str, color, badge_str) in zip(flat, kpi_results):
        cell['value_txt'].set_text(val_str)
        cell['badge_bg'].set_facecolor(color)
        cell['badge_txt'].set_text(badge_str)
        cell['badge_txt'].set_color(BG)


def start():
    """Build dashboard, run FuncAnimation, block until window closed."""
    gen = step_generator()
    _, refs = next(gen)
    s1, m2 = refs['s1'], refs['m2']
    fs = refs['fs']

    fig, axes = _build_figure()

    pump_h = _init_schematic(axes['pump'])
    dyna_h = _init_dynacard(axes['dyna'])
    sens_h = _init_sensors(axes['sensors'])
    kpi_h  = _init_kpis(axes['kpis'])

    time_txt = fig.text(0.95, 0.98, 't = 0.00 s',
                        color=FG_DIM, fontsize=8, ha='right', va='top')

    cycle = {k: [] for k in ('wh_load', 'pl_load', 'pl_pos', 'pl_vel')}
    last_sign = [0]
    frame_count = [0]

    def animate(_frame):
        try:
            t, state = next(gen)
        except Exception:
            anim.event_source.stop()
            return

        frame_count[0] += 1
        _update_schematic(pump_h, state, refs)
        _update_dynacard(dyna_h, state, refs)

        x_surf = float(state.get(s1.x1, 0.0))
        sign   = 1 if x_surf >= 0 else -1
        cycle['wh_load'].append(float(state.get(s1.f1, 0.0)) / 1000.0)
        cycle['pl_load'].append((-float(state.get(m2.f2, 0.0)) + fs[1]) / 1000.0)
        cycle['pl_pos'].append(float(state.get(m2.x, 0.0)))
        cycle['pl_vel'].append(float(state.get(m2.v, 0.0)))

        # Update KPIs at every cycle boundary, and also every 20 frames
        # once enough data has accumulated so the panel populates quickly.
        at_boundary = last_sign[0] < 0 and sign >= 0 and len(cycle['wh_load']) > 5
        at_interval = frame_count[0] % 20 == 0 and len(cycle['wh_load']) >= 20
        if at_boundary or at_interval:
            kpi_results = _compute_kpis(
                cycle['wh_load'], cycle['pl_load'],
                cycle['pl_pos'],  cycle['pl_vel'])
            _update_kpis(kpi_h, kpi_results)
            if at_boundary:
                for lst in cycle.values():
                    lst.clear()
        last_sign[0] = sign

        _update_sensors(sens_h, t, state, refs)
        time_txt.set_text(f't = {t:.2f} s')

    anim = FuncAnimation(fig, animate, interval=100, blit=False, cache_frame_data=False)
    plt.show()
