
import io
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter

from engines.classic import scan_classic_patterns
from symbols.metadata import get_stock_info


WHITE = "#FFFFFF"
BLACK = "#000000"
NAVY = "#0B1D32"
GREEN = "#15966D"
RED = "#D94B4B"
GRAY = "#778596"
LIGHT_GRAY = "#E7ECF2"

VOLUME_BB_LENGTH = 20
VOLUME_BB_MULTIPLIER = 2.0

RIYADH_TIMEZONE = ZoneInfo("Asia/Riyadh")


EVENT_NAMES = {
    "DOUBLE_TOP": "قمتان متماثلتان",
    "DOUBLE_BOTTOM": "قاعان متماثلان",
    "BULLISH_BREAKOUT": "اختراق مقاومة مؤكد",
    "BEARISH_BREAKDOWN": "كسر دعم مؤكد",
}


def validate_chart_data(df):
    required = {"open", "high", "low", "close", "volume"}

    return (
        isinstance(df, pd.DataFrame)
        and required.issubset(df.columns)
        and not df.empty
    )


def prepare_chart_data(df, candles=65):
    data = df.copy()
    data["_source_position"] = np.arange(len(data))

    columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "_source_position",
    ]

    data = data[columns].copy()

    for column in columns[:-1]:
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

    average = volume.rolling(
        VOLUME_BB_LENGTH,
        min_periods=VOLUME_BB_LENGTH
    ).mean()

    std = volume.rolling(
        VOLUME_BB_LENGTH,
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


def get_date_label(value):
    try:
        return pd.Timestamp(value).strftime("%b %d").upper()
    except Exception:
        return str(value)[:10]


def format_riyadh_datetime(value):
    try:
        timestamp = pd.Timestamp(value)

        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")

        timestamp = timestamp.tz_convert(RIYADH_TIMEZONE)

        return timestamp.strftime("%Y-%m-%d %H:%M") + " AST"

    except Exception:
        return "وقت غير متاح"


def draw_candles(ax, data):
    high_volume_mask = get_high_volume_mask(data)

    for position, (_, candle) in enumerate(data.iterrows()):
        opening = float(candle["open"])
        closing = float(candle["close"])
        high = float(candle["high"])
        low = float(candle["low"])

        bullish = closing >= opening
        high_volume = bool(high_volume_mask.iloc[position])

        if high_volume:
            body_color = NAVY
            wick_color = NAVY
            edge_color = NAVY
        elif bullish:
            body_color = WHITE
            wick_color = BLACK
            edge_color = BLACK
        else:
            body_color = BLACK
            wick_color = BLACK
            edge_color = BLACK

        ax.vlines(
            position,
            low,
            high,
            color=wick_color,
            linewidth=1.15,
            zorder=3
        )

        body_bottom = min(opening, closing)

        body_height = max(
            abs(closing - opening),
            max(abs(high - low) * 0.003, 0.000001)
        )

        ax.add_patch(
            Rectangle(
                (position - 0.31, body_bottom),
                0.62,
                body_height,
                facecolor=body_color,
                edgecolor=edge_color,
                linewidth=0.85,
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
        alpha=0.85,
        zorder=2
    )

    ax.set_ylabel(
        "VOLUME",
        fontsize=8,
        color=GRAY,
        fontweight="bold"
    )

    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: format_volume(value))
    )


def build_position_map(data):
    return {
        int(source_position): position
        for position, source_position in enumerate(
            data["_source_position"].to_numpy()
        )
    }


def find_classic_pattern(df, event_type):
    expected_pattern = {
        "DOUBLE_TOP": "Double Top",
        "DOUBLE_BOTTOM": "Double Bottom",
    }.get(event_type)

    if expected_pattern is None:
        return None

    try:
        patterns = scan_classic_patterns(df)

        for pattern in reversed(patterns):
            if not isinstance(pattern, dict):
                continue

            if pattern.get("pattern") != expected_pattern:
                continue

            if pattern.get("status") != "confirmed":
                continue

            return pattern

    except Exception:
        return None

    return None


def draw_classic_event(ax, data, position_map, pattern, event_type):
    points = pattern.get("points", {})

    if not isinstance(points, dict):
        return False

    if event_type == "DOUBLE_TOP":
        first_key = "first_peak"
        second_key = "second_peak"
        event_color = RED
    else:
        first_key = "first_bottom"
        second_key = "second_bottom"
        event_color = GREEN

    first_point = points.get(first_key, {})
    second_point = points.get(second_key, {})
    neckline = points.get("neckline", {})

    try:
        first_index = int(first_point["index"])
        first_price = float(first_point["price"])

        second_index = int(second_point["index"])
        second_price = float(second_point["price"])

        neckline_index = int(neckline["index"])
        neckline_price = float(neckline["price"])

    except (KeyError, TypeError, ValueError):
        return False

    first_position = position_map.get(first_index)
    second_position = position_map.get(second_index)
    neckline_position = position_map.get(neckline_index)

    if (
        first_position is None
        or second_position is None
        or neckline_position is None
    ):
        return False

    if first_position >= second_position:
        return False

    ax.plot(
        [first_position, second_position],
        [first_price, second_price],
        color=event_color,
        linewidth=2.0,
        marker="o",
        markersize=5,
        zorder=8
    )

    right_position = min(
        len(data) - 1,
        second_position + 12
    )

    ax.plot(
        [first_position, right_position],
        [neckline_price, neckline_price],
        color=NAVY,
        linewidth=1.6,
        linestyle="--",
        zorder=7
    )

    ax.scatter(
        [neckline_position],
        [neckline_price],
        color=NAVY,
        s=24,
        zorder=9
    )

    return True


def draw_breakout_event(ax, data, alert):
    try:
        level = float(alert["level"])
        event_type = alert["event_type"]
    except (KeyError, TypeError, ValueError):
        return False

    if event_type == "BULLISH_BREAKOUT":
        color = GREEN
    elif event_type == "BEARISH_BREAKDOWN":
        color = RED
    else:
        return False

    last_position = len(data) - 1
    start_position = max(0, last_position - 12)

    ax.plot(
        [start_position, last_position],
        [level, level],
        color=color,
        linewidth=1.9,
        linestyle="--",
        zorder=7
    )

    ax.scatter(
        [last_position],
        [float(data["close"].iloc[-1])],
        color=color,
        s=48,
        marker="o",
        zorder=9
    )

    return True


def draw_event(ax, df, data, position_map, analysis):
    if not isinstance(analysis, dict):
        return

    alert = analysis.get("event")

    if not isinstance(alert, dict):
        return

    event_type = alert.get("event_type")

    if event_type in {"DOUBLE_TOP", "DOUBLE_BOTTOM"}:
        pattern = find_classic_pattern(df, event_type)

        if pattern is not None:
            draw_classic_event(
                ax,
                data,
                position_map,
                pattern,
                event_type
            )

    elif event_type in {
        "BULLISH_BREAKOUT",
        "BEARISH_BREAKDOWN",
    }:
        draw_breakout_event(
            ax,
            data,
            alert
        )


def format_price_axes(ax):
    ax.yaxis.set_major_locator(MaxNLocator(7))

    ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _: format_number(value)
        )
    )

    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")

    ax.tick_params(
        axis="y",
        labelright=True,
        labelleft=False,
        colors=GRAY,
        labelsize=8,
        length=0,
        pad=8
    )

    ax.grid(
        True,
        color=LIGHT_GRAY,
        linewidth=0.7,
        alpha=0.8
    )

    ax.set_axisbelow(True)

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

    alert = (
        analysis.get("event", {})
        if isinstance(analysis, dict)
        else {}
    )

    if not isinstance(alert, dict):
        alert = {}

    event_type = alert.get("event_type", "")

    event_name = alert.get(
        "event_name",
        EVENT_NAMES.get(event_type, "حدث فني")
    )

    event_color = (
        GREEN
        if alert.get("direction") == "BULLISH"
        else RED
        if alert.get("direction") == "BEARISH"
        else NAVY
    )

    market = alert.get("market", "SA")

    stock_info = get_stock_info(market, symbol)

    stock_name = stock_info.get("name_ar", symbol)
    sector = stock_info.get("sector", "غير مصنف")

    event_timestamp = alert.get("timestamp")

    if event_timestamp is None:
        event_timestamp = df.index[-1]

    chart_datetime = format_riyadh_datetime(
        event_timestamp
    )

    figure = Figure(
        figsize=(14, 8),
        dpi=150,
        facecolor=WHITE
    )

    figure.text(
        0.065,
        0.955,
        str(stock_name),
        fontsize=17,
        color=BLACK,
        fontweight="bold",
        va="center"
    )

    figure.text(
        0.065,
        0.920,
        f"{symbol}  |  {timeframe}  |  {format_number(current_price)}",
        fontsize=9,
        color=GRAY,
        fontweight="bold"
    )

    figure.text(
        0.935,
        0.955,
        "RASED 2.0",
        fontsize=12,
        color=NAVY,
        fontweight="bold",
        ha="right"
    )

    figure.text(
        0.935,
        0.920,
        f"{sector}  |  {event_name}",
        fontsize=9,
        color=event_color,
        fontweight="bold",
        ha="right"
    )

    price_ax = figure.add_axes(
        [0.075, 0.245, 0.87, 0.625]
    )

    volume_ax = figure.add_axes(
        [0.075, 0.085, 0.87, 0.115],
        sharex=price_ax
    )

    price_ax.set_facecolor(WHITE)
    volume_ax.set_facecolor(WHITE)

    draw_candles(price_ax, data)

    position_map = build_position_map(data)

    draw_event(
        price_ax,
        df,
        data,
        position_map,
        analysis
    )

    price_range = float(
        data["high"].max() - data["low"].min()
    )

    padding = max(
        price_range * 0.10,
        abs(current_price) * 0.003,
        0.000001
    )

    price_ax.set_ylim(
        float(data["low"].min()) - padding,
        float(data["high"].max()) + padding
    )

    price_ax.set_xlim(-1, len(data))

    format_price_axes(price_ax)

    price_ax.set_ylabel(
        "PRICE",
        fontsize=8,
        color=GRAY,
        fontweight="bold"
    )

    price_ax.tick_params(
        axis="x",
        labelbottom=False
    )

    draw_volume(volume_ax, data)

    volume_ax.set_xlim(-1, len(data))

    volume_ax.xaxis.set_major_locator(
        MaxNLocator(8, integer=True)
    )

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

    for spine in volume_ax.spines.values():
        spine.set_visible(False)

    volume_ax.tick_params(
        axis="x",
        colors=GRAY,
        labelsize=8,
        length=0
    )

    figure.text(
        0.935,
        0.025,
        f"وقت الحدث: {chart_datetime} | توقيت الرياض",
        fontsize=7,
        color=GRAY,
        ha="right"
    )

    image_buffer = io.BytesIO()

    figure.savefig(
        image_buffer,
        format="png",
        dpi=150,
        facecolor=WHITE,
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
