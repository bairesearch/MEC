from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import dataclass

import numpy as np

import MECglobalDefs as defs


@dataclass
class Config:
    code_length_n: int
    field_degree_m: int
    error_weight_t: int
    train_samples: int
    val_samples: int
    test_samples: int
    hidden_dim: int
    hidden_layers: int
    epochs: int
    batch_size: int
    learning_rate: float
    matrix_mode: str
    backend: str
    device: str
    seed: int


def print_step(number: int, title: str, detail: str) -> None:
    print(f"\nSTEP {number}: {title}")
    print(detail)


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=defs.application_description)
    parser.add_argument(
        defs.argument_name_code_length,
        type=int,
        default=defs.default_code_length,
        help=defs.help_code_length,
    )
    parser.add_argument(
        defs.argument_name_field_degree,
        type=int,
        default=defs.default_field_degree,
        help=defs.help_field_degree,
    )
    parser.add_argument(
        defs.argument_name_errors_per_sample,
        type=int,
        default=defs.default_errors_per_sample,
        help=defs.help_errors_per_sample,
    )
    parser.add_argument(defs.argument_name_train_samples, type=int, default=defs.default_train_samples)
    parser.add_argument(
        defs.argument_name_validation_samples,
        type=int,
        default=defs.default_validation_samples,
    )
    parser.add_argument(defs.argument_name_test_samples, type=int, default=defs.default_test_samples)
    parser.add_argument(
        defs.argument_name_hidden_dimension,
        type=int,
        default=defs.default_hidden_dimension,
        help=defs.help_hidden_dimension,
    )
    parser.add_argument(
        defs.argument_name_hidden_layers,
        type=int,
        default=defs.default_hidden_layers,
        help=defs.help_hidden_layers,
    )
    parser.add_argument(defs.argument_name_epoch_count, type=int, default=defs.default_epoch_count)
    parser.add_argument(defs.argument_name_batch_size, type=int, default=defs.default_batch_size)
    parser.add_argument(
        defs.argument_name_learning_rate,
        type=float,
        default=defs.default_learning_rate,
    )
    parser.add_argument(
        defs.argument_name_matrix_mode,
        choices=defs.matrix_mode_choices,
        default=defs.matrix_mode_auto,
        help=defs.help_matrix_mode,
    )
    parser.add_argument(
        defs.argument_name_backend,
        choices=defs.backend_choices,
        default=defs.backend_auto,
        help=defs.help_backend,
    )
    parser.add_argument(
        defs.argument_name_device,
        choices=defs.device_choices,
        default=defs.device_auto,
        help=defs.help_device,
    )
    parser.add_argument(defs.argument_name_seed, type=int, default=defs.default_seed)
    args = parser.parse_args()

    if args.m < defs.minimum_positive_sample_count:
        raise SystemExit(defs.argument_validation_message_field_degree_positive)
    if args.t < defs.minimum_allowed_error_count or args.t >= args.n:
        raise SystemExit(defs.argument_validation_message_t_range)
    if args.hidden_dim < defs.minimum_hidden_dimension:
        raise SystemExit(defs.argument_validation_message_hidden_dimension_positive)
    if args.hidden_layers < defs.minimum_hidden_layer_count:
        raise SystemExit(defs.argument_validation_message_hidden_layers_positive)
    if compute_syndrome_length(args.m, args.t) >= args.n:
        raise SystemExit(defs.argument_validation_message_syndrome_length_range)
    if min(args.train_samples, args.val_samples, args.test_samples) < defs.minimum_positive_sample_count:
        raise SystemExit(defs.argument_validation_message_dataset_sizes)

    return Config(
        code_length_n=args.n,
        field_degree_m=args.m,
        error_weight_t=args.t,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        test_samples=args.test_samples,
        hidden_dim=args.hidden_dim,
        hidden_layers=args.hidden_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        matrix_mode=args.matrix_mode,
        backend=args.backend,
        device=args.device,
        seed=args.seed,
    )


def has_torch() -> bool:
    return importlib.util.find_spec(defs.backend_torch) is not None


def compute_syndrome_length(field_degree_m: int, error_weight_t: int) -> int:
    return field_degree_m * error_weight_t


def compute_message_length(code_length_n: int, syndrome_length: int) -> int:
    return code_length_n - syndrome_length


def generate_public_matrix_tail(
    syndrome_length: int,
    message_length: int,
    matrix_mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if matrix_mode == defs.matrix_mode_auto:
        matrix_mode = defs.matrix_mode_random
    if matrix_mode == defs.matrix_mode_identity:
        return np.zeros((syndrome_length, message_length), dtype=np.uint8)
    return rng.integers(
        defs.binary_zero_integer,
        defs.binary_upper_bound_exclusive,
        size=(syndrome_length, message_length),
        dtype=np.uint8,
    )


def build_systematic_parity_check(public_matrix_tail: np.ndarray) -> np.ndarray:
    syndrome_length, _ = public_matrix_tail.shape
    identity_block = np.eye(syndrome_length, dtype=np.uint8)
    return np.concatenate([identity_block, public_matrix_tail], axis=defs.second_index)


def sample_binary_messages(
    num_samples: int,
    message_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    return rng.integers(
        defs.binary_zero_integer,
        defs.binary_upper_bound_exclusive,
        size=(num_samples, message_length),
        dtype=np.uint8,
    ).astype(np.float32)


def encode_messages(messages: np.ndarray, public_matrix_tail: np.ndarray) -> np.ndarray:
    parity_part = (messages.astype(np.uint8) @ public_matrix_tail.T) & defs.binary_one_integer
    codewords = np.concatenate([parity_part, messages.astype(np.uint8)], axis=defs.second_index)
    return codewords.astype(np.float32)


def sample_error_vectors(
    num_samples: int,
    code_length_n: int,
    error_weight_t: int,
    rng: np.random.Generator,
) -> np.ndarray:
    errors = np.zeros((num_samples, code_length_n), dtype=np.float32)
    for row in range(num_samples):
        positions = rng.choice(code_length_n, size=error_weight_t, replace=False)
        errors[row, positions] = defs.binary_one_float
    return errors


def apply_sparse_errors(clean_codewords: np.ndarray, errors: np.ndarray) -> np.ndarray:
    received_words = clean_codewords.astype(np.uint8) ^ errors.astype(np.uint8)
    return received_words.astype(np.float32)


def compute_syndromes(binary_words: np.ndarray, parity_check: np.ndarray) -> np.ndarray:
    syndromes = (binary_words.astype(np.uint8) @ parity_check.T) & defs.binary_one_integer
    return syndromes.astype(np.float32)


def build_input_features(
    received_words: np.ndarray,
    syndromes: np.ndarray,
    parity_check: np.ndarray,
) -> np.ndarray:
    parity_float = parity_check.astype(np.float32)
    column_degrees = np.clip(
        parity_float.sum(axis=defs.first_index),
        defs.minimum_column_degree,
        None,
    )
    position_evidence = (syndromes @ parity_float) / column_degrees
    return np.concatenate(
        [received_words, syndromes, position_evidence],
        axis=defs.second_index,
    ).astype(np.float32)


def top_k_decode(probabilities: np.ndarray, error_weight_t: int) -> np.ndarray:
    chosen = np.argpartition(probabilities, -error_weight_t, axis=defs.second_index)[
        :, -error_weight_t:
    ]
    decoded = np.zeros_like(probabilities, dtype=np.float32)
    decoded[np.arange(probabilities.shape[defs.first_index])[:, None], chosen] = defs.binary_one_float
    return decoded


def exact_recovery_rate(predicted: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.all(predicted == truth, axis=defs.second_index)))


def syndrome_match_rate(
    predicted_errors: np.ndarray,
    target_syndromes: np.ndarray,
    parity_check: np.ndarray,
) -> float:
    predicted_syndromes = compute_syndromes(predicted_errors, parity_check)
    return float(np.mean(np.all(predicted_syndromes == target_syndromes, axis=defs.second_index)))


def recover_clean_codewords(
    received_words: np.ndarray,
    predicted_errors: np.ndarray,
) -> np.ndarray:
    clean_codewords = received_words.astype(np.uint8) ^ predicted_errors.astype(np.uint8)
    return clean_codewords.astype(np.float32)


def recover_messages_from_codewords(
    clean_codewords: np.ndarray,
    message_length: int,
) -> np.ndarray:
    message_start = clean_codewords.shape[defs.second_index] - message_length
    return clean_codewords[:, message_start:].astype(np.float32)


def codeword_validity_rate(clean_codewords: np.ndarray, parity_check: np.ndarray) -> float:
    clean_syndromes = compute_syndromes(clean_codewords, parity_check)
    return float(
        np.mean(
            np.all(
                clean_syndromes == defs.binary_zero_float,
                axis=defs.second_index,
            )
        )
    )


def build_network_layer_dimensions(
    input_dim: int,
    hidden_dim: int,
    hidden_layers: int,
    output_dim: int,
) -> tuple[int, ...]:
    return (input_dim, *([hidden_dim] * hidden_layers), output_dim)


class NumpyMLP:
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        hidden_layers: int,
        output_dim: int,
        learning_rate: float,
        seed: int,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.learning_rate = learning_rate
        self.layer_dimensions = build_network_layer_dimensions(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            output_dim=output_dim,
        )
        self.weights = []
        self.biases = []
        for layer_input_dim, layer_output_dim in zip(
            self.layer_dimensions[:-1],
            self.layer_dimensions[1:],
        ):
            self.weights.append(
                rng.normal(
                    defs.binary_zero_float,
                    np.sqrt(defs.he_initialization_numerator / layer_input_dim),
                    size=(layer_input_dim, layer_output_dim),
                ).astype(np.float32)
            )
            self.biases.append(np.zeros(layer_output_dim, dtype=np.float32))

    @staticmethod
    def sigmoid(values: np.ndarray) -> np.ndarray:
        clipped = np.clip(values, defs.sigmoid_clip_minimum, defs.sigmoid_clip_maximum)
        return defs.binary_one_float / (defs.binary_one_float + np.exp(-clipped))

    def forward(self, features: np.ndarray) -> tuple[np.ndarray, tuple[list[np.ndarray], list[np.ndarray]]]:
        layer_inputs = [features]
        hidden_linears = []
        activations = features
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            linear = activations @ weight + bias
            hidden_linears.append(linear)
            activations = np.maximum(linear, defs.relu_floor_value)
            layer_inputs.append(activations)
        logits = activations @ self.weights[-1] + self.biases[-1]
        return logits, (layer_inputs, hidden_linears)

    def train_batch(self, features: np.ndarray, labels: np.ndarray) -> float:
        logits, cache = self.forward(features)
        layer_inputs, hidden_linears = cache
        probs = self.sigmoid(logits)
        eps = defs.binary_cross_entropy_epsilon
        loss = -np.mean(
            labels * np.log(probs + eps)
            + (defs.binary_one_float - labels)
            * np.log(defs.binary_one_float - probs + eps)
        )

        dlogits = (probs - labels) / (
            labels.shape[defs.first_index] * labels.shape[defs.second_index]
        )
        weight_gradients = [np.zeros_like(weight) for weight in self.weights]
        bias_gradients = [np.zeros_like(bias) for bias in self.biases]
        weight_gradients[-1] = layer_inputs[-1].T @ dlogits
        bias_gradients[-1] = dlogits.sum(axis=defs.first_index)

        hidden_gradient = dlogits @ self.weights[-1].T
        for layer_index in range(len(hidden_linears) - 1, -1, -1):
            hidden_linear_gradient = hidden_gradient.copy()
            hidden_linear_gradient[
                hidden_linears[layer_index] <= defs.relu_floor_value
            ] = defs.relu_floor_value
            weight_gradients[layer_index] = layer_inputs[layer_index].T @ hidden_linear_gradient
            bias_gradients[layer_index] = hidden_linear_gradient.sum(axis=defs.first_index)
            if layer_index > defs.zero_count:
                hidden_gradient = hidden_linear_gradient @ self.weights[layer_index].T

        for layer_index in range(len(self.weights)):
            self.weights[layer_index] -= self.learning_rate * weight_gradients[layer_index].astype(
                np.float32
            )
            self.biases[layer_index] -= self.learning_rate * bias_gradients[layer_index].astype(
                np.float32
            )
        return float(loss)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(features)
        return self.sigmoid(logits).astype(np.float32)


class TorchMLP:
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        hidden_layers: int,
        output_dim: int,
        learning_rate: float,
        device: str,
        seed: int,
    ) -> None:
        import torch

        torch.manual_seed(seed)
        self.torch = torch
        self.device = self.resolve_device(device)
        layer_dimensions = build_network_layer_dimensions(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            output_dim=output_dim,
        )
        layers = []
        final_linear_index = len(layer_dimensions) - 2
        for layer_index, (layer_input_dim, layer_output_dim) in enumerate(
            zip(layer_dimensions[:-1], layer_dimensions[1:])
        ):
            layers.append(torch.nn.Linear(layer_input_dim, layer_output_dim))
            if layer_index < final_linear_index:
                layers.append(torch.nn.ReLU())
        self.model = torch.nn.Sequential(*layers).to(self.device)
        self.loss_fn = torch.nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

    def resolve_device(self, requested: str):
        if requested == defs.device_auto:
            requested = defs.device_cuda if self.torch.cuda.is_available() else defs.device_cpu
        if requested == defs.device_cuda and not self.torch.cuda.is_available():
            raise RuntimeError(defs.cuda_unavailable_message)
        return self.torch.device(requested)

    def train_batch(self, features: np.ndarray, labels: np.ndarray) -> float:
        x = self.torch.as_tensor(features, dtype=self.torch.float32, device=self.device)
        y = self.torch.as_tensor(labels, dtype=self.torch.float32, device=self.device)
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(x)
        loss = self.loss_fn(logits, y)
        loss.backward()
        self.optimizer.step()
        return float(loss.detach().cpu().item())

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            x = self.torch.as_tensor(features, dtype=self.torch.float32, device=self.device)
            probs = self.torch.sigmoid(self.model(x))
        return probs.detach().cpu().numpy().astype(np.float32)


def resolve_backend(requested_backend: str) -> str:
    if requested_backend == defs.backend_auto:
        return defs.backend_torch if has_torch() else defs.backend_numpy
    if requested_backend == defs.backend_torch and not has_torch():
        raise RuntimeError(defs.torch_backend_missing_message)
    return requested_backend


def make_trainer(config: Config, input_dim: int):
    backend = resolve_backend(config.backend)
    if backend == defs.backend_torch:
        return backend, TorchMLP(
            input_dim=input_dim,
            hidden_dim=config.hidden_dim,
            hidden_layers=config.hidden_layers,
            output_dim=config.code_length_n,
            learning_rate=config.learning_rate,
            device=config.device,
            seed=config.seed,
        )
    return backend, NumpyMLP(
        input_dim=input_dim,
        hidden_dim=config.hidden_dim,
        hidden_layers=config.hidden_layers,
        output_dim=config.code_length_n,
        learning_rate=config.learning_rate,
        seed=config.seed,
    )


def train_model(
    trainer,
    config: Config,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    parity_check: np.ndarray,
    val_syndromes: np.ndarray,
) -> None:
    rng = np.random.default_rng(config.seed + defs.training_seed_offset)
    for epoch in range(
        defs.minimum_positive_sample_count,
        config.epochs + defs.training_seed_offset,
    ):
        order = rng.permutation(train_x.shape[defs.first_index])
        batch_losses = []
        for start in range(defs.zero_count, train_x.shape[defs.first_index], config.batch_size):
            stop = start + config.batch_size
            batch = order[start:stop]
            batch_loss = trainer.train_batch(train_x[batch], train_y[batch])
            batch_losses.append(batch_loss)

        val_probs = trainer.predict_proba(val_x)
        val_pred = top_k_decode(val_probs, config.error_weight_t)
        val_exact = exact_recovery_rate(val_pred, val_y)
        val_match = syndrome_match_rate(val_pred, val_syndromes, parity_check)
        epoch_display = str(epoch).zfill(defs.epoch_display_width)
        loss_display = f"{np.mean(batch_losses):.{defs.loss_display_decimal_places}f}"
        val_exact_display = f"{val_exact:.{defs.metric_display_decimal_places}f}"
        val_match_display = f"{val_match:.{defs.metric_display_decimal_places}f}"
        print(
            "  "
            f"epoch {epoch_display} "
            f"loss={loss_display} "
            f"val_exact={val_exact_display} "
            f"val_syndrome_match={val_match_display}"
        )


def summarize_example(
    test_messages: np.ndarray,
    received_words: np.ndarray,
    probabilities: np.ndarray,
    predicted_errors: np.ndarray,
    true_errors: np.ndarray,
    recovered_messages: np.ndarray,
) -> dict[str, object]:
    predicted_positions = np.flatnonzero(predicted_errors[defs.first_index]).tolist()
    true_positions = np.flatnonzero(true_errors[defs.first_index]).tolist()
    top_probabilities = probabilities[defs.first_index, predicted_positions].round(
        defs.example_probability_round_digits
    ).tolist()
    return {
        "true_message_bits": test_messages[defs.first_index].astype(int).tolist(),
        "observed_received_word": received_words[defs.first_index].astype(int).tolist(),
        "predicted_error_positions": predicted_positions,
        "predicted_position_probabilities": top_probabilities,
        "true_error_positions": true_positions,
        "recovered_message_bits": recovered_messages[defs.first_index].astype(int).tolist(),
    }


def main() -> int:
    config = parse_args()
    rng = np.random.default_rng(config.seed)
    syndrome_length = compute_syndrome_length(config.field_degree_m, config.error_weight_t)
    message_length = compute_message_length(config.code_length_n, syndrome_length)

    print_step(
        defs.step_number_construct_public_matrix,
        defs.step_title_construct_public_matrix,
        defs.step_detail_construct_public_matrix,
    )
    public_matrix_tail = generate_public_matrix_tail(
        syndrome_length,
        message_length,
        config.matrix_mode,
        rng,
    )
    parity_check = build_systematic_parity_check(public_matrix_tail)
    print(
        f"  field_degree_m={config.field_degree_m}, "
        f"error_weight_t={config.error_weight_t}, "
        f"syndrome_length={syndrome_length}, "
        f"message_length={message_length}, "
        f"matrix_mode={config.matrix_mode}, "
        f"public_matrix_tail_shape={public_matrix_tail.shape}, "
        f"parity_check_shape={parity_check.shape}"
    )

    print_step(
        defs.step_number_generate_messages_and_codewords,
        defs.step_title_generate_messages_and_codewords,
        defs.step_detail_generate_messages_and_codewords,
    )
    train_messages = sample_binary_messages(config.train_samples, message_length, rng)
    val_messages = sample_binary_messages(config.val_samples, message_length, rng)
    test_messages = sample_binary_messages(config.test_samples, message_length, rng)
    train_clean = encode_messages(train_messages, public_matrix_tail)
    val_clean = encode_messages(val_messages, public_matrix_tail)
    test_clean = encode_messages(test_messages, public_matrix_tail)
    print(
        f"  train={train_messages.shape[defs.first_index]}, "
        f"val={val_messages.shape[defs.first_index]}, "
        f"test={test_messages.shape[defs.first_index]}, "
        f"clean_codeword_length={train_clean.shape[defs.second_index]}"
    )

    print_step(
        defs.step_number_inject_errors_and_compute_syndromes,
        defs.step_title_inject_errors_and_compute_syndromes,
        defs.step_detail_inject_errors_and_compute_syndromes,
    )
    train_errors = sample_error_vectors(config.train_samples, config.code_length_n, config.error_weight_t, rng)
    val_errors = sample_error_vectors(config.val_samples, config.code_length_n, config.error_weight_t, rng)
    test_errors = sample_error_vectors(config.test_samples, config.code_length_n, config.error_weight_t, rng)
    train_received = apply_sparse_errors(train_clean, train_errors)
    val_received = apply_sparse_errors(val_clean, val_errors)
    test_received = apply_sparse_errors(test_clean, test_errors)
    train_syndromes = compute_syndromes(train_received, parity_check)
    val_syndromes = compute_syndromes(val_received, parity_check)
    test_syndromes = compute_syndromes(test_received, parity_check)
    print(
        f"  received_word_length={train_received.shape[defs.second_index]}, "
        f"syndrome_length={train_syndromes.shape[defs.second_index]}"
    )

    print_step(
        defs.step_number_build_input_features,
        defs.step_title_build_input_features,
        defs.step_detail_build_input_features,
    )
    train_x = build_input_features(train_received, train_syndromes, parity_check)
    val_x = build_input_features(val_received, val_syndromes, parity_check)
    test_x = build_input_features(test_received, test_syndromes, parity_check)
    print(f"  feature_dim={train_x.shape[defs.second_index]}")

    print_step(
        defs.step_number_select_training_backend,
        defs.step_title_select_training_backend,
        defs.step_detail_select_training_backend,
    )
    backend, trainer = make_trainer(config, input_dim=train_x.shape[defs.second_index])
    resolved_device = getattr(trainer, "device", defs.device_cpu)
    print(
        f"  backend={backend}, device={resolved_device}, "
        f"hidden_dim={config.hidden_dim}, hidden_layers={config.hidden_layers}"
    )

    print_step(
        defs.step_number_train_neural_network,
        defs.step_title_train_neural_network,
        defs.step_detail_train_neural_network,
    )
    train_model(trainer, config, train_x, train_errors, val_x, val_errors, parity_check, val_syndromes)

    print_step(
        defs.step_number_decode_held_out_samples,
        defs.step_title_decode_held_out_samples,
        defs.step_detail_decode_held_out_samples,
    )
    test_probs = trainer.predict_proba(test_x)
    test_pred = top_k_decode(test_probs, config.error_weight_t)
    test_exact = exact_recovery_rate(test_pred, test_errors)
    print(f"  test_exact_error_recovery={test_exact:.{defs.metric_display_decimal_places}f}")

    print_step(
        defs.step_number_verify_recovered_codewords,
        defs.step_title_verify_recovered_codewords,
        defs.step_detail_verify_recovered_codewords,
    )
    test_syndrome_match = syndrome_match_rate(test_pred, test_syndromes, parity_check)
    recovered_clean = recover_clean_codewords(test_received, test_pred)
    recovered_messages = recover_messages_from_codewords(recovered_clean, message_length)
    test_codeword_validity = codeword_validity_rate(recovered_clean, parity_check)
    test_message_recovery = exact_recovery_rate(recovered_messages, test_messages)
    print(f"  test_syndrome_match={test_syndrome_match:.{defs.metric_display_decimal_places}f}")
    print(f"  test_codeword_validity={test_codeword_validity:.{defs.metric_display_decimal_places}f}")
    print(f"  test_message_recovery={test_message_recovery:.{defs.metric_display_decimal_places}f}")

    print_step(
        defs.step_number_show_worked_example,
        defs.step_title_show_worked_example,
        defs.step_detail_show_worked_example,
    )
    example = summarize_example(
        test_messages,
        test_received,
        test_probs,
        test_pred,
        test_errors,
        recovered_messages,
    )
    print(json.dumps(example, indent=defs.json_indent_spaces))
    return defs.process_exit_success_code


if __name__ == "__main__":
    raise SystemExit(main())
