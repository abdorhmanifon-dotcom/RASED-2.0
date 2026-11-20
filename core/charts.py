
import io
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter

from symbols.metadata import get_stock_info


WHITE = "#FFFFFF"
BLACK = "#000000"
DARK_BLUE = "#123B6D"
BULLISH_GREEN = "#159B59"
BEARISH_RED = "#D93025"
LIGHT_GRAY = "#E5E5E5"
FOOTER_GRAY = "#E0E0E0"

RIYADH_TIMEZONE = ZoneInfo("Asia/Riyadh")

BRAND_FOOTER = "RASED 2.0"
TELEGRAM_FOOTER = "Telegram: RASED 2.0"

HIGH_VOLUME_MULTIPLIER = 1.5
VOLUME_AVERAGE_LENGTH = 20

EVENT_NAMES = {
    "DOUBLE_TOP": "تأكيد نموذج القمتين",
    "DOUBLE_BOTTOM": "تأكيد نموذج القاعين",
    "RECTANGLE": "نموذج المستطيل",
    "RECTANGLE_BREAKOUT": "اختراق المستطيل",
    "RECTANGLE_BREAKDOWN": "كسر المستطيل",
    "TRIANGLE_BREAKOUT": "اختراق المثلث",
    "TRIANGLE_BREAKDOWN": "كسر المثلث",
    "UPTREND_BREAKDOWN": "كسر خط الاتجاه الصاعد",
    "DOWNTREND_BREAKOUT": "اختراق خط الاتجاه الهابط",
    "BULLISH_BREAKOUT": "اختراق مقاومة مؤكد",
    "BEARISH_BREAKDOWN": "كسر دعم مؤكد",
    "RETEST_CONFIRMED": "إعادة اختبار مؤكدة",
}


def validate_chart_data(df):
    required = {
        "open",
        "high",
        "low",
        "close",
        "volume",
    }

    return (
        isinstance(df, pd.DataFrame)
        and required.issubset(df.columns)
        and not df.empty
    )


def prepare_chart_data(df, candles=65):
    data = df.copy()

    data["_source_timestamp"] = list(data.index)

    columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "_source_timestamp",
    ]

    data = data[columns].copy()

    for column in [
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    data = data.dropna(
        subset=[
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]
    )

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

        timestamp = timestamp.tz_convert(
            RIYADH_TIMEZONE
        )

        return timestamp.strftime("%b %d %Y")

    except Exception:
        return "غير متاح"


def get_event_title(alert):
    event_type = str(
        alert.get("event_type", "")
    ).upper()

    return alert.get(
        "event_name",
        EVENT_NAMES.get(
            event_type,
            "حدث فني"
        )
    )


def get_high_volume_mask(data):
    average_volume = data["volume"].rolling(
        VOLUME_AVERAGE_LENGTH,
        min_periods=VOLUME_AVERAGE_LENGTH
    ).mean()

    return (
        average_volume.notna()
        & (
            data["volume"]
            >= average_volume * HIGH_VOLUME_MULTIPLIER
        )
    )


def draw_candles(ax, data):
    high_volume_mask = get_high_volume_mask(data)

    for position, (_, candle) in enumerate(data.iterrows()):
        opening = float(candle["open"])
        closing = float(candle["close"])
        high = float(candle["high"])
        low = float(candle["low"])

        bullish = closing >= opening
        high_volume = bool(
            high_volume_mask.iloc[position]
        )

        if high_volume:
            color = DARK_BLUE
        elif bullish:
            color = BULLISH_GREEN
        else:
            color = BEARISH_RED

        ax.vlines(
            position,
            low,
            high,
            color=color,
            linewidth=1.15,
            zorder=3
        )

        body_bottom = min(
            opening,
            closing
        )

        body_height = max(
            abs(closing - opening),
            max(
                abs(high - low) * 0.003,
                0.000001
            )
        )

        ax.add_patch(
            Rectangle(
                (position - 0.34, body_bottom),
                0.68,
                body_height,
                facecolor=color,
                edgecolor=color,
                linewidth=0.9,
                zorder=4
            )
        )


def normalize_timestamp(value):
    try:
        timestamp = pd.Timestamp(value)

        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")

        return timestamp.tz_convert("UTC")

    except Exception:
        return None


def find_event_position(data, event_timestamp):
    target = normalize_timestamp(
        event_timestamp
    )

    if target is None:
        return None

    for position, value in enumerate(
        data["_source_timestamp"].tolist()
    ):
        current = normalize_timestamp(value)

        if current is not None and current == target:
            return position

    return None


def get_event_level(alert):
    chart_data = alert.get(
        "chart_data",
        {}
    )

    if not isinstance(chart_data, dict):
        chart_data = {}

    value = chart_data.get(
        "event_level",
        alert.get("level")
    )

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(value):
        return None

    return value


def get_event_direction(alert):
    direction = str(
        alert.get("direction", "")
    ).upper()

    event_type = str(
        alert.get("event_type", "")
    ).upper()

    if direction in {
        "BULLISH",
        "LONG",
        "BUY",
        "UP",
    }:
        return "BULLISH"

    if direction in {
        "BEARISH",
        "SHORT",
        "SELL",
        "DOWN",
    }:
        return "BEARISH"

    if (
        "BULLISH" in event_type
        or "BREAKOUT" in event_type
        or "BOTTOM" in event_type
        or "UPTREND" in event_type
    ):
        return "BULLISH"

    if (
        "BEARISH" in event_type
        or "BREAKDOWN" in event_type
        or "TOP" in event_type
        or "DOWNTREND" in event_type
    ):
        return "BEARISH"

    return None


def get_event_direction_color(alert):
    direction = get_event_direction(alert)

    if direction == "BULLISH":
        return BULLISH_GREEN

    if direction == "BEARISH":
        return BEARISH_RED

    return DARK_BLUE


def draw_event_level(
    ax,
    data,
    level,
    event_position,
    color,
):
    if level is None:
        return False

    last_position = len(data) - 1

    if event_position is None:
        start_position = 0
    else:
        start_position = event_position

    ax.plot(
        [
            start_position,
            last_position,
        ],
        [
            level,
            level,
        ],
        color=color,
        linewidth=1.8,
        linestyle=(0, (5, 3)),
        zorder=7
    )

    if event_position is None:
        ax.annotate(
            "مستوى الحدث - الشمعة خارج النطاق",
            xy=(last_position, level),
            xytext=(-8, 9),
            textcoords="offset points",
            fontsize=8,
            color=color,
            ha="right",
            va="bottom",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": WHITE,
                "edgecolor": color,
                "linewidth": 0.7,
            },
            annotation_clip=True,
            zorder=9
        )

    return True


def draw_event_marker(
    ax,
    data,
    event_position,
    alert,
    color,
):
    if event_position is None:
        return False

    candle = data.iloc[event_position]

    event_price = float(
        candle["close"]
    )

    event_type = str(
        alert.get("event_type", "")
    ).upper()

    direction = get_event_direction(alert)

    if event_type == "RETEST_CONFIRMED":
        marker = "D"
        marker_size = 100

    elif direction == "BEARISH":
        marker = "v"
        marker_size = 110

    elif direction == "BULLISH":
        marker = "^"
        marker_size = 110

    else:
        marker = "o"
        marker_size = 90

    ax.scatter(
        event_position,
        event_price,
        marker=marker,
        s=marker_size,
        color=color,
        edgecolors=WHITE,
        linewidths=1.1,
        zorder=10
    )

    return True


def draw_event_label(
    ax,
    data,
    event_position,
    level,
    alert,
    color,
):
    if event_position is None:
        return

    candle = data.iloc[event_position]

    label_price = (
        level
        if level is not None
        else float(candle["close"])
    )

    label = get_event_title(alert)

    ax.annotate(
        label,
        xy=(
            event_position,
            label_price
        ),
        xytext=(
            8,
            12
        ),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color=color,
        ha="left",
        va="bottom",
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": WHITE,
            "edgecolor": color,
            "linewidth": 0.8,
        },
        annotation_clip=True,
        zorder=11
    )


def draw_event(
    ax,
    data,
    alert,
):
    if not isinstance(alert, dict):
        return None

    event_type = str(
        alert.get("event_type", "")
    ).upper()

    if not event_type:
        return None

    event_position = find_event_position(
        data,
        alert.get("timestamp")
    )

    level = get_event_level(alert)

    color = get_event_direction_color(
        alert
    )

    level_drawn = draw_event_level(
        ax,
        data,
        level,
        event_position,
        color
    )

    marker_drawn = draw_event_marker(
        ax,
        data,
        event_position,
        alert,
        color
    )

    if event_position is not None:
        draw_event_label(
            ax,
            data,
            event_position,
            level,
            alert,
            color
        )

    if not level_drawn and not marker_drawn:
        return None

    return {
        "level": level,
        "position": event_position,
    }


def format_price_axes(ax):
    ax.yaxis.set_major_locator(
        MaxNLocator(8)
    )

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

    figure.patches.extend([
        left_box,
        right_box,
    ])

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

    current_price = float(
        data["close"].iloc[-1]
    )

    alert = (
        analysis.get("event", {})
        if isinstance(analysis, dict)
        else {}
    )

    if not isinstance(alert, dict):
        alert = {}

    event_title = get_event_title(
        alert
    )

    market = alert.get(
        "market",
        "SA"
    )

    stock_info = get_stock_info(
        market,
        symbol
    ) or {}

    stock_name = stock_info.get(
        "name_ar",
        symbol
    )

    event_timestamp = alert.get(
        "timestamp"
    )

    event_date = format_event_date(
        event_timestamp
    )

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

    draw_candles(
        price_ax,
        data
    )

    event_visual = draw_event(
        price_ax,
        data,
        alert
    )

    minimum_price = float(
        data["low"].min()
    )

    maximum_price = float(
        data["high"].max()
    )

    if event_visual and event_visual["level"] is not None:
        minimum_price = min(
            minimum_price,
            event_visual["level"]
        )

        maximum_price = max(
            maximum_price,
            event_visual["level"]
        )

    price_range = maximum_price - minimum_price

    padding = max(
        price_range * 0.08,
        abs(current_price) * 0.003,
        0.000001
    )

    price_ax.set_ylim(
        minimum_price - padding,
        maximum_price + padding
    )

    price_ax.set_xlim(
        -1,
        len(data) + 1
    )

    format_price_axes(
        price_ax
    )

    price_ax.xaxis.set_major_locator(
        MaxNLocator(
            9,
            integer=True
        )
    )

    tick_positions = [
        int(position)
        for position in price_ax.get_xticks()
        if 0 <= int(position) < len(data)
    ]

    price_ax.set_xticks(
        tick_positions
    )

    price_ax.set_xticklabels(
        [
            get_date_label(
                data.index[position]
            )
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

    draw_current_price(
        price_ax,
        current_price
    )

    draw_footer(
        figure
    )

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
