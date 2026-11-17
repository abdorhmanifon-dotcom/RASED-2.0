
import io
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.lines import Line2D


NAVY = "#0B1D32"
NAVY_LIGHT = "#142B45"
GOLD = "#D5AC55"
GOLD_LIGHT = "#F3D58B"
GREEN = "#15966D"
GREEN_LIGHT = "#E5F5EE"
RED = "#D94B4B"
RED_LIGHT = "#FCEBEC"
BLUE = "#2878D0"
DARK_BLUE = "#0B1D32"
GRAY = "#778596"
LIGHT_GRAY = "#E7ECF2"
WHITE = "#FFFFFF"
DARK = "#18283B"
BLACK = "#000000"

VOLUME_BB_LENGTH = 20
VOLUME_BB_MULTIPLIER = 2.0
MARUBOZU_BODY_RATIO = 0.90


def validate_chart_data(df):
    required = {"open", "high", "low", "close", "volume"}

    if not isinstance(df, pd.DataFrame):
        return False

    if not required.issubset(df.columns):
        return False

    return not df.empty


def prepare_chart_data(df, candles=65):
    data = df.copy()

    data = data[
        ["open", "high", "low", "close", "volume"]
    ].copy()

    for column in data.columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    data = data[
        (data["high"] >= data["low"])
        & (data["high"] >= data["open"])
        & (data["high"] >= data["close"])
        & (data["low"] <= data["open"])
        & (data["low"] <= data["close"])
        & (data["volume"] >= 0)
    ]

    return data.tail(candles)


def get_high_volume_mask(data):
    volume = data["volume"].astype(float)

    volume_average = volume.rolling(
        window=VOLUME_BB_LENGTH,
        min_periods=VOLUME_BB_LENGTH
    ).mean()

    volume_std = volume.rolling(
        window=VOLUME_BB_LENGTH,
        min_periods=VOLUME_BB_LENGTH
    ).std(ddof=0)

    volume_upper = (
        volume_average
        + VOLUME_BB_MULTIPLIER * volume_std
    )

    return (
        volume > volume_upper
    ).fillna(False)


def format_number(value):
    value = float(value)

    if abs(value) >= 1000:
        return f"{value:,.2f}"

    if abs(value) >= 1:
        return f"{value:,.2f}"

    return f"{value:.4f}"


def format_volume(value):
    value = float(value)

    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"

    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"

    if value >= 1_000:
        return f"{value / 1_000:.1f}K"

    return f"{value:,.0f}"


def get_direction(analysis):
    if not isinstance(analysis, dict):
        return "NEUTRAL"

    direction = analysis.get("direction", "NEUTRAL")

    if direction not in {"BULLISH", "BEARISH"}:
        return "NEUTRAL"

    return direction


def get_signal_color(direction):
    if direction == "BULLISH":
        return GREEN

    if direction == "BEARISH":
        return RED

    return GRAY


def draw_rounded_box(
    figure,
    x,
    y,
    width,
    height,
    facecolor,
    edgecolor=None,
    radius=0.012,
    linewidth=1
):
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        transform=figure.transFigure,
        facecolor=facecolor,
        edgecolor=edgecolor or facecolor,
        linewidth=linewidth,
        zorder=-1
    )

    figure.patches.append(box)


def draw_candles(ax, data):
    high_volume_mask = get_high_volume_mask(data)

    for position, (_, candle) in enumerate(data.iterrows()):
        opening = float(candle["open"])
        closing = float(candle["close"])
        high = float(candle["high"])
        low = float(candle["low"])

        bullish = closing >= opening

        candle_range = high - low
        body_size = abs(closing - opening)

        is_marubozu = (
            candle_range > 0
            and body_size / candle_range >= MARUBOZU_BODY_RATIO
        )

        high_volume = bool(high_volume_mask.iloc[position])

        if high_volume:
            color = DARK_BLUE
            wick_color = DARK_BLUE
            edge_color = DARK_BLUE

        elif is_marubozu:
            color = GREEN if bullish else RED
            wick_color = color
            edge_color = color

        elif bullish:
            color = WHITE
            wick_color = BLACK
            edge_color = BLACK

        else:
            color = BLACK
            wick_color = BLACK
            edge_color = BLACK

        ax.vlines(
            position,
            low,
            high,
            color=wick_color,
            linewidth=1.35,
            zorder=3
        )

        body_bottom = min(opening, closing)
        body_height = abs(closing - opening)

        minimum_height = max(
            abs(high - low) * 0.003,
            abs(closing) * 0.00001,
            0.000001
        )

        body_height = max(
            body_height,
            minimum_height
        )

        ax.add_patch(
            Rectangle(
                (position - 0.31, body_bottom),
                0.62,
                body_height,
                facecolor=color,
                edgecolor=edge_color,
                linewidth=0.9,
                zorder=4
            )
        )


def draw_volume(ax, data):
    colors = [
        GREEN if row["close"] >= row["open"] else RED
        for _, row in data.iterrows()
    ]

    ax.bar(
        np.arange(len(data)),
        data["volume"].to_numpy(dtype=float),
        width=0.64,
        color=colors,
        alpha=0.82,
        zorder=2
    )

    ax.set_ylabel(
        "VOLUME",
        fontsize=8,
        color=GRAY,
        fontweight="bold",
        labelpad=8
    )

    ax.yaxis.set_major_locator(
        MaxNLocator(3)
    )

    ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _: format_volume(value)
        )
    )


def format_price_axes(ax):
    ax.yaxis.set_major_locator(
        MaxNLocator(7)
    )

    ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _: format_number(value)
        )
    )

    ax.grid(
        True,
        color=LIGHT_GRAY,
        linewidth=0.8,
        alpha=0.85
    )

    ax.set_axisbelow(True)

    ax.tick_params(
        axis="y",
        colors=GRAY,
        labelsize=8,
        length=0,
        pad=8
    )

    ax.tick_params(
        axis="x",
        colors=GRAY,
        labelsize=8,
        length=0
    )

    for spine in ax.spines.values():
        spine.set_visible(False)


def get_date_label(value):
    try:
        date = pd.Timestamp(value)

        months = {
            1: "JAN",
            2: "FEB",
            3: "MAR",
            4: "APR",
            5: "MAY",
            6: "JUN",
            7: "JUL",
            8: "AUG",
            9: "SEP",
            10: "OCT",
            11: "NOV",
            12: "DEC",
        }

        return f"{months[date.month]} {date.day}"

    except Exception:
        return str(value)[:10]


def draw_header(
    figure,
    symbol,
    timeframe,
    current_price,
    direction
):
    direction_color = get_signal_color(direction)

    header = FancyBboxPatch(
        (0.025, 0.875),
        0.95,
        0.105,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        transform=figure.transFigure,
        facecolor=NAVY,
        edgecolor=NAVY,
        linewidth=1,
        zorder=-1
    )

    figure.patches.append(header)

    figure.text(
        0.055,
        0.934,
        "RASED",
        fontsize=25,
        color=WHITE,
        fontweight="bold",
        va="center"
    )

    figure.text(
        0.173,
        0.934,
        "2.0",
        fontsize=22,
        color=GOLD,
        fontweight="bold",
        va="center"
    )

    figure.text(
        0.057,
        0.899,
        "SMART TRADING ALERTS",
        fontsize=8,
        color="#C6D0DD",
        fontweight="bold"
    )

    figure.text(
        0.355,
        0.932,
        str(symbol),
        fontsize=21,
        color=WHITE,
        fontweight="bold",
        va="center"
    )

    figure.text(
        0.355,
        0.898,
        f"{timeframe}  |  PRICE {format_number(current_price)}",
        fontsize=9,
        color=GOLD_LIGHT,
        fontweight="bold"
    )

    figure.text(
        0.945,
        0.937,
        datetime.now(timezone.utc).strftime(
            "%Y-%m-%d  %H:%M UTC"
        ),
        fontsize=9,
        color=WHITE,
        ha="right"
    )

    figure.text(
        0.945,
        0.899,
        f"MARKET SIGNAL  |  {direction}",
        fontsize=9,
        color=direction_color,
        fontweight="bold",
        ha="right"
    )


def draw_analysis_panel(
    figure,
    analysis,
    direction,
    ema_direction,
    volume_value
):
    x = 0.765
    y = 0.285
    width = 0.205
    height = 0.555

    draw_rounded_box(
        figure,
        x,
        y,
        width,
        height,
        NAVY,
        edgecolor=NAVY,
        radius=0.018
    )

    score = 0

    if isinstance(analysis, dict):
        score = analysis.get("score", 0)

    try:
        score = max(0, min(100, float(score)))
    except (TypeError, ValueError):
        score = 0

    direction_color = get_signal_color(direction)

    direction_label = {
        "BULLISH": "BULLISH",
        "BEARISH": "BEARISH",
        "NEUTRAL": "NEUTRAL",
    }[direction]

    figure.text(
        0.867,
        0.807,
        "SIGNAL ANALYSIS",
        fontsize=11,
        color=GOLD_LIGHT,
        fontweight="bold",
        ha="center"
    )

    draw_rounded_box(
        figure,
        0.78,
        0.681,
        0.175,
        0.095,
        direction_color,
        radius=0.012
    )

    figure.text(
        0.867,
        0.727,
        direction_label,
        fontsize=15,
        color=WHITE,
        fontweight="bold",
        ha="center",
        va="center"
    )

    figure.text(
        0.867,
        0.624,
        f"{score:.0f}",
        fontsize=30,
        color=GOLD_LIGHT,
        fontweight="bold",
        ha="center"
    )

    figure.text(
        0.867,
        0.589,
        "SIGNAL SCORE / 100",
        fontsize=8,
        color="#C6D0DD",
        fontweight="bold",
        ha="center"
    )

    figure.add_artist(
        Line2D(
            [0.785, 0.95],
            [0.56, 0.56],
            transform=figure.transFigure,
            color="#38506A",
            linewidth=0.8
        )
    )

    details = [
        ("TREND", direction_label, direction_color),
        ("EMA 20", ema_direction, BLUE),
        ("VOLUME", format_volume(volume_value), GOLD_LIGHT),
    ]

    if isinstance(analysis, dict):
        quality = analysis.get("quality")
        if quality:
            details.append(
                ("QUALITY", str(quality).replace("_", " "), GOLD_LIGHT)
            )

        engine_count = analysis.get("engine_count")
        if engine_count is not None:
            details.append(
                ("ENGINES", str(engine_count), WHITE)
            )

    start_y = 0.525

    for label, value, color in details:
        figure.text(
            0.79,
            start_y,
            label,
            fontsize=8,
            color="#AEBBCB",
            fontweight="bold",
            va="center"
        )

        figure.text(
            0.95,
            start_y,
            str(value),
            fontsize=8,
            color=color,
            fontweight="bold",
            ha="right",
            va="center"
        )

        start_y -= 0.052


def draw_bottom_cards(
    figure,
    support,
    resistance,
    current_price,
    analysis
):
    cards = [
        (0.035, "CURRENT PRICE", format_number(current_price), BLUE),
        (0.345, "REFERENCE SUPPORT", format_number(support), GREEN),
        (0.655, "REFERENCE RESISTANCE", format_number(resistance), RED),
    ]

    for x, title, value, color in cards:
        draw_rounded_box(
            figure,
            x,
            0.105,
            0.29,
            0.105,
            NAVY,
            edgecolor=GOLD,
            radius=0.012,
            linewidth=0.9
        )

        figure.text(
            x + 0.145,
            0.174,
            title,
            fontsize=8,
            color=GOLD_LIGHT,
            fontweight="bold",
            ha="center"
        )

        figure.text(
            x + 0.145,
            0.132,
            value,
            fontsize=15,
            color=color,
            fontweight="bold",
            ha="center"
        )

    score = 0
    quality = "NOT AVAILABLE"

    if isinstance(analysis, dict):
        try:
            score = float(analysis.get("score", 0))
        except (TypeError, ValueError):
            score = 0

        quality = analysis.get(
            "quality",
            "NOT AVAILABLE"
        )

    figure.text(
        0.5,
        0.073,
        f"RASED ANALYSIS  |  SCORE {score:.0f}/100  |  {quality}",
        fontsize=9,
        color=NAVY,
        fontweight="bold",
        ha="center"
    )

    figure.text(
        0.5,
        0.035,
        "TRADE SMARTER, NOT HARDER",
        fontsize=9,
        color=GOLD,
        fontweight="bold",
        ha="center"
    )


def create_chart(
    df,
    symbol,
    timeframe="1d",
    analysis=None,
    candles=65
):
    if not validate_chart_data(df):
        raise ValueError("Invalid or empty chart data")

    data = prepare_chart_data(
        df,
        candles=candles
    )

    if len(data) < 2:
        raise ValueError(
            "Not enough candles to create chart"
        )

    current_price = float(data["close"].iloc[-1])

    direction = get_direction(analysis)

    ema20 = data["close"].ewm(
        span=20,
        adjust=False
    ).mean()

    ema_direction = (
        "UP"
        if ema20.iloc[-1] > ema20.iloc[-2]
        else "DOWN"
        if ema20.iloc[-1] < ema20.iloc[-2]
        else "FLAT"
    )

    volume_value = float(data["volume"].iloc[-1])

    reference_data = data.tail(
        min(30, len(data))
    )

    support = float(reference_data["low"].min())
    resistance = float(reference_data["high"].max())

    figure = Figure(
        figsize=(16, 10),
        dpi=150,
        facecolor="#F4F6F9"
    )

    draw_header(
        figure,
        symbol,
        timeframe,
        current_price,
        direction
    )

    price_ax = figure.add_axes(
        [0.065, 0.315, 0.665, 0.505]
    )

    volume_ax = figure.add_axes(
        [0.065, 0.235, 0.665, 0.075],
        sharex=price_ax
    )

    price_ax.set_facecolor(WHITE)
    volume_ax.set_facecolor(WHITE)

    positions = np.arange(len(data))

    draw_candles(
        price_ax,
        data
    )

    price_ax.plot(
        positions,
        ema20.to_numpy(dtype=float),
        color=BLUE,
        linewidth=2.1,
        label="EMA 20",
        zorder=5
    )

    price_ax.axhline(
        resistance,
        color=RED,
        linestyle="--",
        linewidth=1.2,
        alpha=0.9
    )

    price_ax.axhline(
        support,
        color=GREEN,
        linestyle="--",
        linewidth=1.2,
        alpha=0.9
    )

    price_ax.axhline(
        current_price,
        color=NAVY,
        linestyle=":",
        linewidth=1.1,
        alpha=0.7
    )

    price_ax.text(
        max(0, len(data) - 1),
        resistance,
        f"  R  {format_number(resistance)}",
        color=RED,
        fontsize=8,
        fontweight="bold",
        ha="right",
        va="bottom",
        bbox={
            "facecolor": WHITE,
            "edgecolor": "none",
            "alpha": 0.85,
            "pad": 2
        }
    )

    price_ax.text(
        max(0, len(data) - 1),
        support,
        f"  S  {format_number(support)}",
        color=GREEN,
        fontsize=8,
        fontweight="bold",
        ha="right",
        va="top",
        bbox={
            "facecolor": WHITE,
            "edgecolor": "none",
            "alpha": 0.85,
            "pad": 2
        }
    )

    price_ax.set_xlim(
        -1,
        len(data) + 1
    )

    price_range = float(
        data["high"].max() - data["low"].min()
    )

    padding = max(
        price_range * 0.09,
        abs(current_price) * 0.003,
        0.000001
    )

    price_ax.set_ylim(
        float(data["low"].min()) - padding,
        float(data["high"].max()) + padding
    )

    format_price_axes(price_ax)

    price_ax.set_ylabel(
        "PRICE",
        fontsize=8,
        color=GRAY,
        fontweight="bold",
        labelpad=9
    )

    price_ax.tick_params(
        axis="x",
        labelbottom=False
    )

    price_ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=WHITE,
        edgecolor=LIGHT_GRAY,
        fontsize=8
    )

    draw_volume(
        volume_ax,
        data
    )

    volume_ax.set_xlim(
        -1,
        len(data) + 1
    )

    volume_ax.xaxis.set_major_locator(
        MaxNLocator(8, integer=True)
    )

    format_price_axes(volume_ax)

    tick_positions = volume_ax.get_xticks()
    tick_positions = [
        int(position)
        for position in tick_positions
        if 0 <= int(position) < len(data)
    ]

    volume_ax.set_xticks(tick_positions)

    volume_ax.set_xticklabels(
        [
            get_date_label(data.index[position])
            for position in tick_positions
        ],
        fontsize=8,
        color=GRAY
    )

    draw_analysis_panel(
        figure,
        analysis,
        direction,
        ema_direction,
        volume_value
    )

    draw_bottom_cards(
        figure,
        support,
        resistance,
        current_price,
        analysis
    )

    figure.text(
        0.965,
        0.012,
        "RASED 2.0",
        fontsize=7,
        color=GRAY,
        ha="right"
    )

    image_buffer = io.BytesIO()

    figure.savefig(
        image_buffer,
        format="png",
        dpi=150,
        facecolor=figure.get_facecolor(),
        bbox_inches="tight",
        pad_inches=0.12
    )

    image_buffer.seek(0)

    return image_buffer


def generate_chart(
    df,
    symbol,
    timeframe="1d",
    analysis=None
):
    return create_chart(
        df=df,
        symbol=symbol,
        timeframe=timeframe,
        analysis=analysis
    )
