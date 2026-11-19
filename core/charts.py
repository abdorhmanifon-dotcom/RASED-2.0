
import io
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter

from engines.classic import scan_classic_patterns
from engines.pivots import detect_pivots
from symbols.metadata import get_stock_info


WHITE = "#FFFFFF"
BLACK = "#000000"
DARK_BLUE = "#123B6D"
LIGHT_GRAY = "#E5E5E5"
FOOTER_GRAY = "#E0E0E0"

RIYADH_TIMEZONE = ZoneInfo("Asia/Riyadh")

BRAND_FOOTER = "RASED 2.0"
TELEGRAM_FOOTER = "Telegram: RASED 2.0"

HIGH_VOLUME_MULTIPLIER = 1.5
VOLUME_AVERAGE_LENGTH = 20

EVENT_NAMES = {
    "DOUBLE_TOP": "نموذج قمة مزدوجة",
    "DOUBLE_BOTTOM": "نموذج قاع مزدوج",
    "RECTANGLE": "نموذج مستطيل",
    "RECTANGLE_BREAKOUT": "اختراق نموذج المستطيل",
    "RECTANGLE_BREAKDOWN": "كسر نموذج المستطيل",
    "ASCENDING_TRIANGLE": "مثلث صاعد",
    "DESCENDING_TRIANGLE": "مثلث هابط",
    "SYMMETRICAL_TRIANGLE": "مثلث متماثل",
    "TRIANGLE": "نموذج مثلث",
    "UPTREND": "خط اتجاه صاعد",
    "DOWNTREND": "خط اتجاه هابط",
    "BULLISH_BREAKOUT": "اختراق مقاومة",
    "BEARISH_BREAKDOWN": "كسر دعم",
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
    event_type = str(alert.get("event_type", "")).upper()

    return alert.get(
        "event_name",
        EVENT_NAMES.get(event_type, "نموذج فني")
    )


def get_high_volume_mask(data):
    average_volume = data["volume"].rolling(
        VOLUME_AVERAGE_LENGTH,
        min_periods=VOLUME_AVERAGE_LENGTH
    ).mean()

    return (
        average_volume.notna()
        & (data["volume"] >= average_volume * HIGH_VOLUME_MULTIPLIER)
    )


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
            color = DARK_BLUE
            edge_color = DARK_BLUE
        elif bullish:
            color = WHITE
            edge_color = BLACK
        else:
            color = BLACK
            edge_color = BLACK

        ax.vlines(
            position,
            low,
            high,
            color=edge_color,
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
                (position - 0.34, body_bottom),
                0.68,
                body_height,
                facecolor=color,
                edgecolor=edge_color,
                linewidth=0.9,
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


def find_classic_pattern(df, event_type, timeframe="1h"):
    expected_patterns = {
        "DOUBLE_TOP": {"Double Top"},
        "DOUBLE_BOTTOM": {"Double Bottom"},
        "RECTANGLE": {"Rectangle"},
        "RECTANGLE_BREAKOUT": {"Rectangle"},
        "RECTANGLE_BREAKDOWN": {"Rectangle"},
        "ASCENDING_TRIANGLE": {"Ascending Triangle"},
        "DESCENDING_TRIANGLE": {"Descending Triangle"},
        "SYMMETRICAL_TRIANGLE": {"Symmetrical Triangle"},
        "TRIANGLE": {
            "Ascending Triangle",
            "Descending Triangle",
            "Symmetrical Triangle",
        },
        "UPTREND": {"Uptrend"},
        "DOWNTREND": {"Downtrend"},
    }

    expected = expected_patterns.get(
        str(event_type).upper()
    )

    if expected is None:
        return None

    try:
        patterns = scan_classic_patterns(
            df,
            timeframe=timeframe
        )

        for pattern in reversed(patterns):
            if not isinstance(pattern, dict):
                continue

            if pattern.get("pattern") not in expected:
                continue

            return pattern

    except Exception:
        return None

    return None


def get_point_position(point, position_map):
    if not isinstance(point, dict):
        return None

    try:
        source_index = int(point["index"])
    except (KeyError, TypeError, ValueError):
        return None

    return position_map.get(source_index)


def get_point_price(point):
    if not isinstance(point, dict):
        return None

    try:
        price = float(point["price"])
    except (KeyError, TypeError, ValueError):
        return None

    if not np.isfinite(price):
        return None

    return price


def draw_confirmed_pivots(
    ax,
    df,
    data,
    position_map,
    timeframe
):
    try:
        result = detect_pivots(
            df,
            timeframe=timeframe,
            include_minor=True
        )
    except Exception:
        return

    if not isinstance(result, dict):
        return

    pivots = result.get("all", [])

    if not isinstance(pivots, list):
        return

    for pivot in pivots:
        if not isinstance(pivot, dict):
            continue

        if str(pivot.get("strength", "")).upper() != "MAJOR":
            continue

        position = get_point_position(
            pivot,
            position_map
        )

        price = get_point_price(pivot)

        if position is None or price is None:
            continue

        pivot_type = str(
            pivot.get("type", "")
        ).upper()

        if pivot_type == "HIGH":
            marker = "v"
        elif pivot_type == "LOW":
            marker = "^"
        else:
            continue

        ax.scatter(
            position,
            price,
            marker=marker,
            s=27,
            color=BLACK,
            edgecolors=WHITE,
            linewidths=0.45,
            zorder=8
        )


def draw_horizontal_level(
    ax,
    data,
    position_map,
    level,
    start_index=None,
    end_index=None,
    linewidth=1.8,
    linestyle=(0, (5, 3)),
):
    try:
        level = float(level)
    except (TypeError, ValueError):
        return False

    if not np.isfinite(level):
        return False

    last_position = len(data) - 1

    if start_index is None:
        start_position = max(0, last_position - 20)
    else:
        start_position = position_map.get(
            int(start_index),
            0
        )

    if end_index is None:
        end_position = last_position
    else:
        end_position = position_map.get(
            int(end_index),
            last_position
        )

    start_position = max(
        0,
        min(start_position, last_position)
    )

    end_position = max(
        0,
        min(end_position, last_position)
    )

    if start_position > end_position:
        start_position, end_position = (
            end_position,
            start_position
        )

    ax.plot(
        [start_position, end_position],
        [level, level],
        color=BLACK,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=7
    )

    return True


def draw_price_line(
    ax,
    data,
    position_map,
    first_point,
    second_point,
    linewidth=1.8,
    linestyle="-",
):
    first_position = get_point_position(
        first_point,
        position_map
    )

    second_position = get_point_position(
        second_point,
        position_map
    )

    first_price = get_point_price(first_point)
    second_price = get_point_price(second_point)

    if (
        first_price is None
        or second_price is None
        or first_position is None
        or second_position is None
    ):
        return False

    if first_position == second_position:
        return False

    ax.plot(
        [first_position, second_position],
        [first_price, second_price],
        color=BLACK,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=7
    )

    return True


def draw_projected_line(
    ax,
    data,
    position_map,
    first_point,
    second_point,
):
    if not isinstance(first_point, dict):
        return False

    if not isinstance(second_point, dict):
        return False

    try:
        first_index = int(first_point["index"])
        second_index = int(second_point["index"])
        first_price = float(first_point["price"])
        second_price = float(second_point["price"])
    except (KeyError, TypeError, ValueError):
        return False

    if second_index == first_index:
        return False

    if not all(np.isfinite(v) for v in (
        first_price,
        second_price,
    )):
        return False

    visible_start = int(
        data["_source_position"].iloc[0]
    )

    visible_end = int(
        data["_source_position"].iloc[-1]
    )

    if second_index < visible_start:
        return False

    slope = (
        second_price - first_price
    ) / (second_index - first_index)

    clipped_start = max(
        first_index,
        visible_start
    )

    clipped_end = min(
        second_index,
        visible_end
    )

    if clipped_start > clipped_end:
        return False

    start_price = (
        first_price
        + slope * (clipped_start - first_index)
    )

    end_price = (
        first_price
        + slope * (clipped_end - first_index)
    )

    start_position = position_map.get(clipped_start)
    end_position = position_map.get(clipped_end)

    if start_position is None or end_position is None:
        return False

    ax.plot(
        [start_position, end_position],
        [start_price, end_price],
        color=BLACK,
        linewidth=1.8,
        zorder=7
    )

    return True


def draw_classic_event(ax, data, position_map, pattern, event_type):
    points = pattern.get("points", {})

    if not isinstance(points, dict):
        return False

    event_type = str(event_type).upper()

    if event_type == "DOUBLE_TOP":
        try:
            first_point = points["first_peak"]
            second_point = points["second_peak"]
            neckline = points["neckline"]
        except KeyError:
            return False

        first_position = get_point_position(
            first_point,
            position_map
        )

        second_position = get_point_position(
            second_point,
            position_map
        )

        first_price = get_point_price(first_point)
        second_price = get_point_price(second_point)
        neckline_price = get_point_price(neckline)

        if (
            first_position is None
            or second_position is None
            or first_price is None
            or second_price is None
            or neckline_price is None
            or first_position >= second_position
        ):
            return False

        ax.plot(
            [first_position, second_position],
            [first_price, second_price],
            color=BLACK,
            linewidth=1.5,
            zorder=7
        )

        return draw_horizontal_level(
            ax,
            data,
            position_map,
            neckline_price,
            start_index=first_point["index"],
        )

    if event_type == "DOUBLE_BOTTOM":
        try:
            first_point = points["first_bottom"]
            second_point = points["second_bottom"]
            neckline = points["neckline"]
        except KeyError:
            return False

        first_position = get_point_position(
            first_point,
            position_map
        )

        second_position = get_point_position(
            second_point,
            position_map
        )

        first_price = get_point_price(first_point)
        second_price = get_point_price(second_point)
        neckline_price = get_point_price(neckline)

        if (
            first_position is None
            or second_position is None
            or first_price is None
            or second_price is None
            or neckline_price is None
            or first_position >= second_position
        ):
            return False

        ax.plot(
            [first_position, second_position],
            [first_price, second_price],
            color=BLACK,
            linewidth=1.5,
            zorder=7
        )

        return draw_horizontal_level(
            ax,
            data,
            position_map,
            neckline_price,
            start_index=first_point["index"],
        )

    if event_type in {
        "RECTANGLE",
        "RECTANGLE_BREAKOUT",
        "RECTANGLE_BREAKDOWN",
    }:
        try:
            resistance = points["resistance"]
            support = points["support"]

            resistance_start = resistance["start"]
            resistance_end = resistance["end"]

            support_start = support["start"]
            support_end = support["end"]

        except (KeyError, TypeError):
            return False

        top_drawn = draw_horizontal_level(
            ax,
            data,
            position_map,
            get_point_price(resistance_end),
            start_index=resistance_start.get("index"),
            end_index=resistance_end.get("index"),
            linestyle="-",
        )

        bottom_drawn = draw_horizontal_level(
            ax,
            data,
            position_map,
            get_point_price(support_end),
            start_index=support_start.get("index"),
            end_index=support_end.get("index"),
            linestyle="-",
        )

        return top_drawn or bottom_drawn

    if event_type in {
        "ASCENDING_TRIANGLE",
        "DESCENDING_TRIANGLE",
        "SYMMETRICAL_TRIANGLE",
        "TRIANGLE",
    }:
        try:
            upper_start = points["upper_start"]
            upper_end = points["upper_end"]
            lower_start = points["lower_start"]
            lower_end = points["lower_end"]
        except KeyError:
            return False

        upper_drawn = draw_projected_line(
            ax,
            data,
            position_map,
            upper_start,
            upper_end,
        )

        lower_drawn = draw_projected_line(
            ax,
            data,
            position_map,
            lower_start,
            lower_end,
        )

        return upper_drawn or lower_drawn

    if event_type in {"UPTREND", "DOWNTREND"}:
        try:
            start_point = points["start"]
            end_point = points["end"]
        except KeyError:
            return False

        return draw_projected_line(
            ax,
            data,
            position_map,
            start_point,
            end_point,
        )

    return False


def draw_breakout_event(ax, data, alert):
    try:
        level = float(alert["level"])
        event_type = str(alert["event_type"]).upper()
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


def normalize_event_type(alert):
    event_type = str(
        alert.get("event_type", "")
    ).upper().strip()

    pattern_name = str(
        alert.get("pattern", "")
    ).upper().strip()

    candidates = {
        event_type,
        pattern_name,
        event_type.replace(" ", "_"),
        pattern_name.replace(" ", "_"),
    }

    aliases = {
        "DOUBLE TOP": "DOUBLE_TOP",
        "DOUBLE BOTTOM": "DOUBLE_BOTTOM",
        "RECTANGLE": "RECTANGLE",
        "ASCENDING TRIANGLE": "ASCENDING_TRIANGLE",
        "DESCENDING TRIANGLE": "DESCENDING_TRIANGLE",
        "SYMMETRICAL TRIANGLE": "SYMMETRICAL_TRIANGLE",
        "UPTREND": "UPTREND",
        "DOWNTREND": "DOWNTREND",
    }

    for candidate in candidates:
        if candidate in aliases:
            return aliases[candidate]

    for candidate in candidates:
        if candidate in EVENT_NAMES:
            return candidate

    if "DOUBLE_TOP" in event_type:
        return "DOUBLE_TOP"

    if "DOUBLE_BOTTOM" in event_type:
        return "DOUBLE_BOTTOM"

    if "RECTANGLE" in event_type:
        return "RECTANGLE"

    if "ASCENDING_TRIANGLE" in event_type:
        return "ASCENDING_TRIANGLE"

    if "DESCENDING_TRIANGLE" in event_type:
        return "DESCENDING_TRIANGLE"

    if "SYMMETRICAL_TRIANGLE" in event_type:
        return "SYMMETRICAL_TRIANGLE"

    if "TRIANGLE" in event_type:
        return "TRIANGLE"

    if "UPTREND" in event_type:
        return "UPTREND"

    if "DOWNTREND" in event_type:
        return "DOWNTREND"

    return event_type


def draw_event(
    ax,
    df,
    data,
    position_map,
    analysis,
    timeframe="1h"
):
    if not isinstance(analysis, dict):
        return

    alert = analysis.get("event")

    if not isinstance(alert, dict):
        return

    event_type = normalize_event_type(alert)

    if event_type in {
        "BULLISH_BREAKOUT",
        "BEARISH_BREAKDOWN",
    }:
        draw_breakout_event(
            ax,
            data,
            alert
        )
        return

    supported_patterns = {
        "DOUBLE_TOP",
        "DOUBLE_BOTTOM",
        "RECTANGLE",
        "RECTANGLE_BREAKOUT",
        "RECTANGLE_BREAKDOWN",
        "ASCENDING_TRIANGLE",
        "DESCENDING_TRIANGLE",
        "SYMMETRICAL_TRIANGLE",
        "TRIANGLE",
        "UPTREND",
        "DOWNTREND",
    }

    if event_type not in supported_patterns:
        return

    points = alert.get("points")

    pattern = None

    if isinstance(points, dict) and points:
        pattern = {
            "pattern": alert.get("pattern", ""),
            "points": points,
        }
    else:
        pattern = find_classic_pattern(
            df,
            event_type,
            timeframe=timeframe
        )

    if pattern is None:
        return

    draw_classic_event(
        ax,
        data,
        position_map,
        pattern,
        event_type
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

    price_ax = figure.add_axes(
        [0.035, 0.145, 0.91, 0.705]
    )

    price_ax.set_facecolor(WHITE)

    draw_candles(price_ax, data)

    position_map = build_position_map(data)

    draw_confirmed_pivots(
        price_ax,
        df,
        data,
        position_map,
        timeframe
    )

    draw_event(
        price_ax,
        df,
        data,
        position_map,
        analysis,
        timeframe=timeframe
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
