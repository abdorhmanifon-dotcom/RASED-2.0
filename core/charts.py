
import io
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter


NAVY = "#0B1D32"
GOLD = "#D5AC55"
GREEN = "#15966D"
RED = "#D94B4B"
BLUE = "#2878D0"
DARK_BLUE = "#0B1D32"
GRAY = "#778596"
LIGHT_GRAY = "#E7ECF2"
WHITE = "#FFFFFF"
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
    data = data[["open", "high", "low", "close", "volume"]].copy()

    for column in data.columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.replace([np.inf, -np.inf], np.nan).dropna()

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

    average = volume.rolling(
        window=VOLUME_BB_LENGTH,
        min_periods=VOLUME_BB_LENGTH
    ).mean()

    std = volume.rolling(
        window=VOLUME_BB_LENGTH,
        min_periods=VOLUME_BB_LENGTH
    ).std(ddof=0)

    upper = average + VOLUME_BB_MULTIPLIER * std

    return (volume > upper).fillna(False)


def format_number(value):
    value = float(value)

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


def get_date_label(value):
    try:
        date = pd.Timestamp(value)
        return date.strftime("%b %d").upper()
    except Exception:
        return str(value)[:10]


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
        body_height = max(
            abs(closing - opening),
            max(abs(high - low) * 0.003, abs(closing) * 0.00001, 0.000001)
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

    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: format_volume(value))
    )


def format_price_axes(ax):
    ax.yaxis.set_major_locator(MaxNLocator(8))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: format_number(value))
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


def create_chart(
    df,
    symbol,
    timeframe="1d",
    analysis=None,
    candles=65
):
    if not validate_chart_data(df):
        raise ValueError("Invalid or empty chart data")

    data = prepare_chart_data(df, candles=candles)

    if len(data) < 2:
        raise ValueError("Not enough candles to create chart")

    current_price = float(data["close"].iloc[-1])
    direction = get_direction(analysis)
    direction_color = get_signal_color(direction)

    ema20 = data["close"].ewm(
        span=20,
        adjust=False
    ).mean()

    reference_data = data.tail(min(30, len(data)))

    support = float(reference_data["low"].min())
    resistance = float(reference_data["high"].max())

    figure = Figure(
        figsize=(16, 9),
        dpi=150,
        facecolor=WHITE
    )

    figure.text(
        0.055,
        0.955,
        str(symbol),
        fontsize=21,
        color=NAVY,
        fontweight="bold",
        va="center"
    )

    figure.text(
        0.055,
        0.922,
        f"{timeframe}  |  PRICE {format_number(current_price)}",
        fontsize=9,
        color=GRAY,
        fontweight="bold"
    )

    figure.text(
        0.945,
        0.955,
        f"RASED 2.0  |  {direction}",
        fontsize=11,
        color=direction_color,
        fontweight="bold",
        ha="right",
        va="center"
    )

    figure.text(
        0.945,
        0.922,
        datetime.now(timezone.utc).strftime("%Y-%m-%d  %H:%M UTC"),
        fontsize=8,
        color=GRAY,
        ha="right"
    )

    price_ax = figure.add_axes([0.075, 0.235, 0.89, 0.635])
    volume_ax = figure.add_axes(
        [0.075, 0.085, 0.89, 0.115],
        sharex=price_ax
    )

    price_ax.set_facecolor(WHITE)
    volume_ax.set_facecolor(WHITE)

    positions = np.arange(len(data))

    draw_candles(price_ax, data)

    price_ax.plot(
        positions,
        ema20.to_numpy(dtype=float),
        color=BLUE,
        linewidth=2.0,
        label="EMA 20",
        zorder=5
    )

    price_ax.axhline(
        resistance,
        color=RED,
        linestyle="--",
        linewidth=1.1,
        alpha=0.8
    )

    price_ax.axhline(
        support,
        color=GREEN,
        linestyle="--",
        linewidth=1.1,
        alpha=0.8
    )

    price_ax.axhline(
        current_price,
        color=NAVY,
        linestyle=":",
        linewidth=1.0,
        alpha=0.65
    )

    price_ax.text(
        len(data) - 1,
        resistance,
        f" R {format_number(resistance)} ",
        color=RED,
        fontsize=8,
        fontweight="bold",
        ha="right",
        va="bottom",
        bbox={
            "facecolor": WHITE,
            "edgecolor": "none",
            "alpha": 0.9,
            "pad": 2
        }
    )

    price_ax.text(
        len(data) - 1,
        support,
        f" S {format_number(support)} ",
        color=GREEN,
        fontsize=8,
        fontweight="bold",
        ha="right",
        va="top",
        bbox={
            "facecolor": WHITE,
            "edgecolor": "none",
            "alpha": 0.9,
            "pad": 2
        }
    )

    price_range = float(data["high"].max() - data["low"].min())

    padding = max(
        price_range * 0.09,
        abs(current_price) * 0.003,
        0.000001
    )

    price_ax.set_ylim(
        float(data["low"].min()) - padding,
        float(data["high"].max()) + padding
    )

    price_ax.set_xlim(-1, len(data) + 1)

    format_price_axes(price_ax)

    price_ax.set_ylabel(
        "PRICE",
        fontsize=8,
        color=GRAY,
        fontweight="bold",
        labelpad=9
    )

    price_ax.tick_params(axis="x", labelbottom=False)

    price_ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=WHITE,
        edgecolor=LIGHT_GRAY,
        fontsize=8
    )

    draw_volume(volume_ax, data)

    volume_ax.set_xlim(-1, len(data) + 1)
    volume_ax.xaxis.set_major_locator(MaxNLocator(8, integer=True))

    format_price_axes(volume_ax)

    tick_positions = [
        int(position)
        for position in volume_ax.get_xticks()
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

    figure.text(
        0.965,
        0.025,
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
        pad_inches=0.08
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
