"""
ml/letter_predict.py
====================
Converts P300 Target/Non-target probabilities into a predicted letter.

Grid:
A B C D E F
G H I J K L
M N O P Q R
S T U V W X
Y Z _ _ _ _

Also provides the full-chain function predict_letter_from_epochs(),
which takes raw EEG epochs + which row/col each epoch belongs to,
runs them through the trained model (predict.py), and returns the
final predicted letter. This is the piece that connects:

    UI event log (row/col + timestamps)
        -> EEG epochs cut around those timestamps
        -> predict.py (model -> P(target) per epoch)
        -> predict_letter_from_epochs() (this file)
        -> final letter
"""

import numpy as np
import predict


# ============================================================
# GRID
# ============================================================

ROWS = 5
COLS = 6

CHARACTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

chars = CHARACTERS + ["_"] * (
    ROWS * COLS - len(CHARACTERS)
)

GRID = [
    chars[r * COLS:(r + 1) * COLS]
    for r in range(ROWS)
]


# ============================================================
# PREDICT LETTER FROM PROBABILITY EVENTS
# ============================================================

def predict_letter(events):
    """
    events: list of ("row"|"col", index, probability), one or more
    complete sequences worth. Scores are summed across sequences.

    Returns: (letter, best_row, best_col, row_scores, col_scores)
    """

    row_scores = np.zeros(ROWS)
    col_scores = np.zeros(COLS)

    for event_type, index, probability in events:

        if event_type == "row":
            row_scores[index] += probability

        elif event_type == "col":
            col_scores[index] += probability

    best_row = int(np.argmax(row_scores))
    best_col = int(np.argmax(col_scores))

    letter = GRID[best_row][best_col]

    return (
        letter,
        best_row,
        best_col,
        row_scores,
        col_scores
    )


# ============================================================
# FULL CHAIN: RAW EEG EPOCHS -> LETTER
# ============================================================

def predict_letter_from_epochs(epochs, metadata, model=None, scaler=None):
    """
    epochs   : array, shape (n_epochs, n_channels, n_timepoints)
               one EEG epoch per flash (row or column), across
               one or more full sequences.
    metadata : list of (event_type, index), same length as epochs,
               e.g. [("row", 0), ("row", 1), ..., ("col", 0), ...]
               This must match the order the UI logged flashes in
               (see data/p300_events_*.csv: 'event_type' and 'index').

    Returns: (letter, best_row, best_col, row_scores, col_scores)
    """

    epochs = np.asarray(epochs)

    if len(epochs) != len(metadata):
        raise ValueError(
            f"epochs ({len(epochs)}) and metadata ({len(metadata)}) "
            "must be the same length - one entry per flash."
        )

    predictions, probabilities = predict.predict_epochs(epochs, model, scaler)

    events = [
        (event_type, index, float(prob))
        for (event_type, index), prob in zip(metadata, probabilities)
    ]

    return predict_letter(events)


# ============================================================
# DEMO
# ============================================================

def demo_from_scores():
    """Original demo: hand-picked probabilities, no model involved."""

    print("\n==============================")
    print("P300 LETTER PREDICTION (from hardcoded scores)")
    print("==============================")

    for row in GRID:
        print(" ".join(row))

    events = []
    events.extend([
        ("row", 0, 0.05),
        ("row", 1, 0.95),
        ("row", 2, 0.04),
        ("row", 3, 0.03),
        ("row", 4, 0.02),
    ])
    events.extend([
        ("col", 0, 0.04),
        ("col", 1, 0.93),
        ("col", 2, 0.03),
        ("col", 3, 0.02),
        ("col", 4, 0.03),
        ("col", 5, 0.04),
    ])

    letter, row, col, row_scores, col_scores = predict_letter(events)

    print(f"\nPredicted Letter : {letter}  (Row {row + 1}, Col {col + 1})")


def demo_from_epochs():
    """Full-chain demo: fake raw EEG epochs -> model -> letter.
    Simulates one sequence (5 rows + 6 cols) where the target is 'H'
    (row index 1, col index 1), same convention as train.py's dummy
    P300 bump so the trained model actually reacts to it.
    """

    print("\n==============================")
    print("P300 LETTER PREDICTION (full chain: epochs -> model -> letter)")
    print("==============================")

    np.random.seed(7)
    n_channels, n_timepoints = 4, 100
    p300_start, p300_end = 35, 60

    metadata = [("row", r) for r in range(ROWS)] + [("col", c) for c in range(COLS)]
    epochs = []

    target_row, target_col = 1, 1  # 'H'

    for event_type, idx in metadata:
        epoch = np.random.randn(n_channels, n_timepoints) * 0.5
        is_target_flash = (event_type == "row" and idx == target_row) or \
                           (event_type == "col" and idx == target_col)
        if is_target_flash:
            epoch[:, p300_start:p300_end] += 1.5
        epochs.append(epoch)

    epochs = np.array(epochs)

    letter, row, col, row_scores, col_scores = predict_letter_from_epochs(epochs, metadata)

    print(f"\nTrue target letter was: H (row 2, col 2)")
    print(f"Predicted Letter       : {letter}  (Row {row + 1}, Col {col + 1})")
    print("\nRow scores:", np.round(row_scores, 3))
    print("Col scores:", np.round(col_scores, 3))


if __name__ == "__main__":
    demo_from_scores()
    demo_from_epochs()
