import math


CONFIGURATIONS = {
    "C1": (1024, 128),
    "C2": (2048, 256),
    "C3": (4096, 384),
    "C4": (8192, 512),
}

EVENT_LENGTHS = [32, 64, 128, 256, 512]

GAP_LENGTH = 32
PREFIX_RATIO = 0.40
BUFFER_RATIO = 0.02

MIN_EVENTS = 2
MAX_EVENTS = 64


def build_layout(
    configuration,
    event_length,
    regime,
):

    nominal_T, H = CONFIGURATIONS[configuration]

    if event_length not in EVENT_LENGTHS:
        raise ValueError("Invalid event length")

    block_length = event_length + GAP_LENGTH

    # Extend context when two events cannot fit.
    minimum_context = math.ceil(
        MIN_EVENTS * block_length
        / (1 - PREFIX_RATIO - BUFFER_RATIO)
    )

    T = max(
        nominal_T,
        minimum_context,
    )

    end_buffer = math.floor(T * BUFFER_RATIO)

    minimum_prefix = math.floor(T * PREFIX_RATIO)

    available = (
        T
        - end_buffer
        - minimum_prefix
    )

    max_events = min(
        MAX_EVENTS,
        available // block_length,
    )

    if regime == "few":

        E = MIN_EVENTS

    elif regime == "many":

        E = max_events

    else:

        raise ValueError(f"Unknown regime: {regime}")

    if E > max_events:
        raise ValueError("Events do not fit in context")

    prefix = (
        T
        - end_buffer
        - E * block_length
    )

    events = []

    for i in range(E):

        start = prefix + i * block_length

        events.append({
            "start": start,
            "end": start + event_length,
        })

    # Future event placed in the middle of
    # the prediction horizon.
    future_length = min(event_length, H)

    future_start = (H - future_length) // 2

    future_end = future_start + future_length

    return {
        "configuration": configuration,
        "nominal_context_length": nominal_T,
        "context_length": T,
        "prediction_length": H,
        "event_length": event_length,
        "regime": regime,
        "n_events": E,
        "observational_prefix": prefix,
        "gap_length": GAP_LENGTH,
        "end_buffer": end_buffer,
        "history_events": events,
        "future_start": future_start,
        "future_end": future_end,
        "future_event_length": future_length,
    }