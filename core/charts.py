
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
GREEN = "#159B59"
RED = "#D93025"
LIGHT_GRAY = "#E5E5E5"
FOOTER_GRAY = "#E0E0E0"
DARK_GRAY = "#333333"

RIYADH_TIMEZONE = ZoneInfo("Asia/Riyadh")

BRAND_FOOTER = "RASED 2.0"
TELEGRAM_FOOTER = "Telegram: RASED 2.0"

EVENT_NAMES = {
    "DOUBLE_TOP": "نموذج قمة مزدوجة",
    "DOUBLE_BOTTOM": "نموذج قاع مزدوج",
    "BULLISH_BREAKOUT": "نموذج اختراق مقاومة",
    "BEARISH_BREAKDOWN": "نموذج كسر دعم",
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


def format_number(value):
    value = float(value)

    if abs(value) >= 1:
        return f"{value:,.2f}"

    return f"{value:.4f}"


def get_date_label(value):
    try:
        return pd.Timestamp(value).strftime("%b %d")
    except Exception:
        return str(value)[:10]


def format_event_date(value):
    try:
        timestamp = pd.Timestamp(value)

        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")

        timestamp = timestamp.tz_convert(RIYADH_TIMEZONE)

        return timestamp.strftime("%b %d %Y")

    except Exception:
        return datetime.now(RIYADH_TIMEZONE).strftime("%b %d %Y")


def get_event_title(alert):
    event_type = alert.get("event_type", "")

    return alert.get(
        "event_name",
        EVENT_NAMES.get(event_type, "نموذج فني")
    )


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
            linewidth=1.25,
            zorder=3
        )

        body_bottom = min(opening, closing)
        body_height = max(
            abs(closing - opening),
            max(abs(high - low) * 0.003, 0.000001)
        )

        ax.add_patch(
            Rectangle(
                (position - 0.34, body_bottom),
                0.68,
                body_height,
                facecolor=color,
                edgecolor=color,
                linewidth=0.8,
                zorder=4
            )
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
    else:
        first_key = "first_bottom"
        second_key = "second_bottom"

    try:
        first_point = points[first_key]
        second_point = points[second_key]
        neckline = points["neckline"]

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

    # وصل القمتين أو القاعين
    ax.plot(
        [first_position, second_position],
        [first_price, second_price],
        color=BLACK,
        linewidth=1.5,
        zorder=7
    )

    # خط العنق
    right_position = len(data) - 1

    ax.plot(
        [first_position, right_position],
        [neckline_price, neckline_price],
        color=BLACK,
        linewidth=1.8,
        linestyle=(0, (5, 3)),
        zorder=7
    )

    return True


def draw_breakout_event(ax, data, alert):
    try:
        level = float(alert["level"])
        event_type = alert["event_type"]
    except (KeyError, TypeError, ValueError):
        return False

    if event_type not in {
        "BULLISH_BREAKOUT",
        "BEARISH_BREAKDOWN",
    }:
        return False

    last_position = len(data) - 1
    start_position = max(0, last_position - 20)

    ax.plot(
        [start_position, last_position],
        [level, level],
        color=BLACK,
        linewidth=1.8,
        linestyle=(0, (5, 3)),
        zorder=7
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
    ax.yaxis.set_major_locator(MaxNLocator(8))

    ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _: format_number(value)
        )
    )

    ax.yaxis.tick_right()

    ax.tick_params(
        axis="y",
        labelright=True,
        labelleft=False,
        colors=BLACK,
        labelsize=10,
        length=5,
        width=1,
        pad=7
    )

    ax.grid(
        True,
        color=LIGHT_GRAY,
        linewidth=0.65,
        alpha=1.0
    )

    ax.set_axisbelow(True)

    for side in ["top", "left"]:
        ax.spines[side].set_visible(False)

    ax.spines["right"].set_color(BLACK)
    ax.spines["right"].set_linewidth(1.0)

    ax.spines["bottom"].set_color(BLACK)
    ax.spines["bottom"].set_linewidth(1.0)


def draw_current_price(ax, price):
    ax.annotate(
        format_number(price),
        xy=(1.0, price),
        xycoords=("axes fraction", "data"),
        xytext=(7, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        color=WHITE,
        fontsize=9,
        fontweight="bold",
        bbox={
            "boxstyle": "square,pad=0.35",
            "facecolor": BLACK,
            "edgecolor": BLACK,
        },
        annotation_clip=False,
        zorder=10
    )


def draw_footer(figure):
    left_box = Rectangle(
        (0.025, 0.025),
        0.47,
        0.052,
        transform=figure.transFigure,
        facecolor=FOOTER_GRAY,
        edgecolor="none",
        zorder=1
    )

    right_box = Rectangle(
        (0.505, 0.025),
        0.47,
        0.052,
        transform=figure.transFigure,
        facecolor=FOOTER_GRAY,
        edgecolor="none",
        zorder=1
    )

    figure.patches.extend([left_box, right_box])

    figure.text(
        0.26,
        0.051,
        BRAND_FOOTER,
        fontsize=12,
        color=BLACK,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=2
    )

    figure.text(
        0.74,
        0.051,
        TELEGRAM_FOOTER,
        fontsize=12,
        color=BLACK,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=2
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
    event_title = get_event_title(alert)

    market = alert.get("market", "SA")

    stock_info = get_stock_info(market, symbol) or {}

    stock_name = stock_info.get("name_ar", symbol)

    event_timestamp = alert.get("timestamp")

    if event_timestamp is None:
        event_timestamp = df.index[-1]

    event_date = format_event_date(event_timestamp)

    figure = Figure(
        figsize=(14, 10.5),
        dpi=120,
        facecolor=WHITE
    )

    # عنوان النموذج
    figure.text(
        0.5,
        0.955,
        event_title,
        fontsize=27,
        color=BLACK,
        fontweight="bold",
        ha="center",
        va="center"
    )

    # بيانات السهم والتاريخ
    subtitle = (
        f"{event_date}    |    "
        f"{timeframe}    |    "
        f"{symbol}    |    "
        f"{stock_name}"
    )

    figure.text(
        0.5,
        0.905,
        subtitle,
        fontsize=16,
        color=BLACK,
        fontweight="bold",
        ha="center",
        va="center"
    )

    # منطقة الشموع
    price_ax = figure.add_axes(
        [0.035, 0.145, 0.91, 0.705]
    )

    price_ax.set_facecolor(WHITE)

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
        price_range * 0.08,
        abs(current_price) * 0.003,
        0.000001
    )

    price_ax.set_ylim(
        float(data["low"].min()) - padding,
        float(data["high"].max()) + padding
    )

    price_ax.set_xlim(-1, len(data) + 1)

    format_price_axes(price_ax)

    # التاريخ أسفل الشارت
    price_ax.xaxis.set_major_locator(
        MaxNLocator(9, integer=True)
    )

    tick_positions = [
        int(position)
        for position in price_ax.get_xticks()
        if 0 <= int(position) < len(data)
    ]

    price_ax.set_xticks(tick_positions)

    price_ax.set_xticklabels(
        [
            get_date_label(data.index[position])
            for position in tick_positions
        ],
        fontsize=10,
        color=BLACK,
        fontweight="bold"
    )

    price_ax.tick_params(
        axis="x",
        colors=BLACK,
        length=4,
        width=1,
        pad=7
    )

    draw_current_price(price_ax, current_price)

    # التذييل
    draw_footer(figure)

    image_buffer = io.BytesIO()

    figure.savefig(
        image_buffer,
        format="png",
        dpi=120,
        facecolor=WHITE,
        pad_inches=0.05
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
