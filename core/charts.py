import io

import numpy as np
import pandas as pd

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


NAVY = "#142B4A"
GOLD = "#C6A15B"
GREEN = "#16866A"
RED = "#C94C4C"
GRAY = "#788493"
LIGHT_GRAY = "#E8ECF1"


def validate_chart_data(df):
    required = {
        "open",
        "high",
        "low",
        "close",
        "volume",
    }

    if not isinstance(df, pd.DataFrame):
        return False

    if not required.issubset(df.columns):
        return False

    return not df.empty


def prepare_chart_data(df, candles=60):
    data = df.copy()

    data = data[
        ["open", "high", "low", "close", "volume"]
    ].copy()

    for column in data.columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna()

    data = data[
        (data["high"] >= data["low"])
        & (data["volume"] >= 0)
    ]

    return data.tail(candles)


def draw_candles(ax, data):
    for position, (_, candle) in enumerate(data.iterrows()):
        opening = float(candle["open"])
        closing = float(candle["close"])
        high = float(candle["high"])
        low = float(candle["low"])

        bullish = closing >= opening

        color = GREEN if bullish else RED

        ax.vlines(
            position,
            low,
            high,
            color=color,
            linewidth=1.2,
            zorder=2
        )

        body_bottom = min(opening, closing)
        body_height = abs(closing - opening)

        minimum_height = max(
            abs(high - low) * 0.002,
            0.000001
        )

        body_height = max(
            body_height,
            minimum_height
        )

        candle_body = Rectangle(
            (position - 0.32, body_bottom),
            0.64,
            body_height,
            facecolor=color,
            edgecolor=color,
            linewidth=0.8,
            zorder=3
        )

        ax.add_patch(candle_body)


def draw_volume(ax, data):
    for position, (_, candle) in enumerate(data.iterrows()):
        color = (
            GREEN
            if candle["close"] >= candle["open"]
            else RED
        )

        ax.bar(
            position,
            candle["volume"],
            width=0.64,
            color=color,
            alpha=0.55
        )

    ax.set_ylabel(
        "Volume",
        color=GRAY,
        fontsize=9
    )


def format_chart_axes(ax, data):
    positions = np.arange(len(data))

    step = max(1, len(data) // 8)

    selected = positions[::step]

    labels = [
        data.index[position].strftime("%m-%d")
        if hasattr(data.index[position], "strftime")
        else str(data.index[position])
        for position in selected
    ]

    ax.set_xticks(selected)
    ax.set_xticklabels(
        labels,
        fontsize=8,
        color=GRAY
    )

    ax.yaxis.set_major_locator(
        MaxNLocator(6)
    )

    ax.grid(
        True,
        color=LIGHT_GRAY,
        linewidth=0.7,
        alpha=0.8
    )

    ax.tick_params(
        axis="y",
        labelsize=8,
        colors=GRAY
    )

    ax.tick_params(
        axis="x",
        length=0
    )

    for spine in ax.spines.values():
        spine.set_visible(False)


def create_chart(
    df,
    symbol,
    timeframe="1d",
    analysis=None,
    candles=60
):
    if not validate_chart_data(df):
        raise ValueError(
            "Invalid or empty chart data"
        )

    data = prepare_chart_data(
        df,
        candles=candles
    )

    if len(data) < 2:
        raise ValueError(
            "Not enough candles to create chart"
        )

    figure = Figure(
        figsize=(12, 8),
        dpi=150,
        facecolor="white"
    )

    price_ax = figure.add_axes(
        [0.09, 0.32, 0.86, 0.52]
    )

    volume_ax = figure.add_axes(
        [0.09, 0.12, 0.86, 0.14],
        sharex=price_ax
    )

    positions = np.arange(len(data))

    price_ax.set_facecolor("white")
    volume_ax.set_facecolor("white")

    draw_candles(
        price_ax,
        data
    )

    draw_volume(
        volume_ax,
        data
    )

    ema20 = data["close"].ewm(
        span=20,
        adjust=False
    ).mean()

    price_ax.plot(
        positions,
        ema20,
        color=GOLD,
        linewidth=1.5,
        label="EMA 20",
        zorder=4
    )

    current_price = float(
        data["close"].iloc[-1]
    )

    price_ax.axhline(
        current_price,
        color=NAVY,
        linestyle="--",
        linewidth=0.8,
        alpha=0.5
    )

    price_ax.text(
        len(data) - 1,
        current_price,
        f"  {current_price:,.2f}",
        color=NAVY,
        fontsize=8,
        fontweight="bold",
        va="bottom"
    )

    format_chart_axes(
        price_ax,
        data
    )

    format_chart_axes(
        volume_ax,
        data
    )

    volume_ax.xaxis.set_major_locator(
        MaxNLocator(8, integer=True)
    )

    volume_ax.set_xlim(
        -1,
        len(data)
    )

    price_ax.tick_params(
        axis="x",
        labelbottom=False
    )

    price_ax.set_ylabel(
        "Price",
        color=GRAY,
        fontsize=9
    )

    price_ax.legend(
        loc="upper left",
        frameon=False,
        fontsize=8
    )

    figure.text(
        0.09,
        0.94,
        "RASED 2.0",
        fontsize=17,
        fontweight="bold",
        color=NAVY
    )

    figure.text(
        0.09,
        0.90,
        f"{symbol}  |  {timeframe}",
        fontsize=10,
        color=GRAY
    )

    figure.text(
        0.95,
        0.94,
        "MARKET ANALYSIS",
        fontsize=9,
        color=GOLD,
        ha="right",
        fontweight="bold"
    )

    if isinstance(analysis, dict):
        direction = analysis.get(
            "direction",
            "NEUTRAL"
        )

        score = analysis.get(
            "score",
            0
        )

        direction_color = (
            GREEN
            if direction == "BULLISH"
            else RED
            if direction == "BEARISH"
            else GRAY
        )

        figure.text(
            0.09,
            0.045,
            f"Signal: {direction}  |  Score: {score}/100",
            fontsize=10,
            color=direction_color,
            fontweight="bold"
        )

    figure.text(
        0.95,
        0.045,
        "RASED INTELLIGENCE",
        fontsize=8,
        color=GOLD,
        ha="right"
    )

    image_buffer = io.BytesIO()

    figure.savefig(
        image_buffer,
        format="png",
        dpi=150,
        facecolor="white",
        bbox_inches="tight"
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
