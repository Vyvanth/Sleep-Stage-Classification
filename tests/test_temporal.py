import numpy as np
import pytest

from sleep_stage_classification.temporal import (
    confidence_gated_predictions,
    estimate_transition_by_record,
    estimate_transition_matrix,
    smooth_by_record,
    viterbi_smooth,
)
from sleep_stage_classification.temporal_models import WindowBiLSTM


def test_transition_matrix_rows_sum_to_one():
    trans = estimate_transition_matrix([0, 0, 1, 1, 2], n_states=3)
    assert np.allclose(trans.sum(axis=1), 1)


def test_viterbi_prefers_temporally_consistent_path():
    probabilities = np.array(
        [
            [0.90, 0.10],
            [0.45, 0.55],
            [0.90, 0.10],
        ]
    )
    transition = np.array([[0.95, 0.05], [0.05, 0.95]])
    path = viterbi_smooth(probabilities, transition, transition_weight=1.0)
    assert path.tolist() == [0, 0, 0]


def test_viterbi_accepts_class_logit_biases():
    probabilities = np.array([[0.55, 0.45], [0.55, 0.45]])
    transition = np.eye(2)

    path = viterbi_smooth(probabilities, transition, class_logit_biases=np.array([0.0, 0.5]))

    assert path.tolist() == [1, 1]


def test_confidence_gate_uses_contextual_prediction_only_when_uncertain():
    output = confidence_gated_predictions(
        stable_predictions=np.array([0, 1, 2]),
        contextual_predictions=np.array([3, 4, 1]),
        confidence=np.array([0.9, 0.4, 0.8]),
        threshold=0.75,
    )

    assert output.tolist() == [0, 4, 2]


def test_record_aware_transition_estimation_does_not_join_record_boundaries():
    transition = estimate_transition_by_record(
        labels=np.array([0, 0, 1, 1]),
        record_ids=np.array(["first", "first", "second", "second"]),
        epoch_indices=np.array([0, 1, 0, 1]),
        n_states=2,
        smoothing=0.0,
    )

    assert np.allclose(transition, np.eye(2))


def test_record_aware_smoothing_preserves_input_row_order():
    probabilities = np.array([[0.1, 0.9], [0.9, 0.1], [0.1, 0.9], [0.9, 0.1]])
    transition = np.eye(2)
    output = smooth_by_record(
        probabilities,
        record_ids=np.array(["second", "first", "second", "first"]),
        epoch_indices=np.array([1, 1, 0, 0]),
        transition_matrix=transition,
        transition_weight=0.0,
    )

    assert output.tolist() == [1, 0, 1, 0]


def test_bilstm_uses_batched_predictions_without_dropping_sequence_centres():
    pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    X = rng.normal(size=(24, 3)).astype(np.float32)
    labels = np.tile(np.arange(5), 5)[:24]
    records = np.array(["a"] * 12 + ["b"] * 12)
    epochs = np.tile(np.arange(12), 2)
    model = WindowBiLSTM(feature_count=3, window_size=3, hidden_size=4, batch_size=4)

    model.fit(X, labels, records, epochs, epochs=1, patience=1)
    prediction = model.predict(X, records, epochs)

    assert np.all(prediction[[0, 11, 12, 23]] == -1)
    assert np.all(prediction[1:11] >= 0)


def test_bilstm_supports_focal_loss_and_subject_validation_groups():
    pytest.importorskip("torch")
    rng = np.random.default_rng(9)
    X = rng.normal(size=(30, 3)).astype(np.float32)
    labels = np.tile(np.arange(5), 6)
    records = np.array(["a"] * 10 + ["b"] * 10 + ["c"] * 10)
    subjects = np.array(["one"] * 10 + ["two"] * 10 + ["three"] * 10)
    epochs = np.tile(np.arange(10), 3)
    model = WindowBiLSTM(
        feature_count=3,
        window_size=3,
        hidden_size=4,
        batch_size=4,
        loss="focal",
        focal_gamma=2.0,
        validation_metric="n1_f1",
    )

    model.fit(X, labels, records, epochs, epochs=1, patience=1, validation_groups=subjects)

    assert 0.0 <= model.validation_n1_f1_ <= 1.0
    assert 0.0 <= model.validation_macro_f1_ <= 1.0


def test_bilstm_can_retrain_selected_configuration_on_all_training_windows():
    pytest.importorskip("torch")
    rng = np.random.default_rng(12)
    X = rng.normal(size=(20, 3)).astype(np.float32)
    labels = np.tile(np.arange(5), 4)
    records = np.array(["a"] * 10 + ["b"] * 10)
    epochs = np.tile(np.arange(10), 2)
    model = WindowBiLSTM(feature_count=3, window_size=3, hidden_size=4, batch_size=4)

    model.fit_full(X, labels, records, epochs, epochs=1)

    assert model.retrained_on_full_training_ is True
    assert np.all(model.predict(X, records, epochs)[1:9] >= 0)
