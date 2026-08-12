import unittest

import numpy as np

import MECglobalDefs as defs
from MECsparse_decoder_demo import (
    NumpyMLP,
    apply_sparse_errors,
    build_network_layer_dimensions,
    build_input_features,
    build_systematic_parity_check,
    codeword_validity_rate,
    compute_syndromes,
    compute_message_length,
    compute_syndrome_length,
    encode_messages,
    exact_recovery_rate,
    generate_public_matrix_tail,
    recover_clean_codewords,
    recover_messages_from_codewords,
    sample_binary_messages,
    sample_error_vectors,
    top_k_decode,
)


class SparseDecoderDemoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(defs.test_rng_seed)
        self.syndrome_length = compute_syndrome_length(
            defs.test_field_degree_m,
            defs.test_error_weight_t,
        )
        self.message_length = compute_message_length(
            defs.test_code_length_n,
            self.syndrome_length,
        )
        self.public_matrix_tail = generate_public_matrix_tail(
            self.syndrome_length,
            self.message_length,
            defs.matrix_mode_random,
            self.rng,
        )
        self.parity_check = build_systematic_parity_check(self.public_matrix_tail)

    def test_derived_lengths_match_test_definitions(self) -> None:
        self.assertEqual(self.syndrome_length, defs.test_syndrome_length)
        self.assertEqual(self.message_length, defs.test_message_length)

    def test_identity_mode_builds_systematic_matrix(self) -> None:
        identity_tail = generate_public_matrix_tail(
            defs.test_syndrome_length,
            defs.test_identity_mode_expected_message_length,
            defs.matrix_mode_identity,
            self.rng,
        )
        parity_check = build_systematic_parity_check(identity_tail)
        left_block = parity_check[:, : defs.test_syndrome_length]
        right_block = parity_check[:, defs.test_syndrome_length :]
        self.assertTrue(np.array_equal(left_block, np.eye(defs.test_syndrome_length, dtype=np.uint8)))
        self.assertTrue(
            np.array_equal(
                right_block,
                np.zeros(
                    (
                        defs.test_syndrome_length,
                        defs.test_identity_mode_expected_message_length,
                    ),
                    dtype=np.uint8,
                ),
            )
        )

    def test_encoded_codewords_have_zero_syndrome(self) -> None:
        messages = sample_binary_messages(
            defs.test_feature_builder_sample_count,
            self.message_length,
            self.rng,
        )
        clean_codewords = encode_messages(messages, self.public_matrix_tail)
        clean_syndromes = compute_syndromes(clean_codewords, self.parity_check)
        self.assertTrue(
            np.array_equal(
                clean_syndromes,
                np.zeros(
                    (
                        defs.test_feature_builder_sample_count,
                        defs.test_syndrome_length,
                    ),
                    dtype=np.float32,
                ),
            )
        )

    def test_sampled_vectors_have_expected_weight(self) -> None:
        errors = sample_error_vectors(
            defs.test_weight_check_sample_count,
            defs.test_code_length_n,
            defs.test_error_weight_t,
            self.rng,
        )
        weights = errors.sum(axis=defs.second_index)
        self.assertTrue(np.all(weights == defs.test_error_weight_t))

    def test_feature_builder_has_expected_shape(self) -> None:
        messages = sample_binary_messages(
            defs.test_feature_builder_sample_count,
            self.message_length,
            self.rng,
        )
        clean_codewords = encode_messages(messages, self.public_matrix_tail)
        errors = sample_error_vectors(
            defs.test_feature_builder_sample_count,
            defs.test_code_length_n,
            defs.test_error_weight_t,
            self.rng,
        )
        received_words = apply_sparse_errors(clean_codewords, errors)
        syndromes = compute_syndromes(received_words, self.parity_check)
        features = build_input_features(received_words, syndromes, self.parity_check)
        expected_feature_dim = (
            defs.test_code_length_n + defs.test_syndrome_length + defs.test_code_length_n
        )
        self.assertEqual(
            features.shape,
            (
                defs.test_feature_builder_sample_count,
                expected_feature_dim,
            ),
        )

    def test_top_k_decode_marks_exactly_t_positions(self) -> None:
        decoded = top_k_decode(defs.test_top_k_probabilities, defs.test_top_k_choice_count)
        self.assertEqual(int(decoded.sum()), defs.test_top_k_choice_count)

    def test_build_network_layer_dimensions_repeats_hidden_width(self) -> None:
        self.assertEqual(
            build_network_layer_dimensions(
                input_dim=defs.test_code_length_n,
                hidden_dim=defs.test_hidden_dimension,
                hidden_layers=defs.test_hidden_layer_count,
                output_dim=defs.test_message_length,
            ),
            (
                defs.test_code_length_n,
                defs.test_hidden_dimension,
                defs.test_hidden_dimension,
                defs.test_hidden_dimension,
                defs.test_message_length,
            ),
        )

    def test_numpy_mlp_supports_multiple_hidden_layers(self) -> None:
        feature_dim = defs.test_code_length_n + defs.test_syndrome_length + defs.test_code_length_n
        expected_layer_dimensions = build_network_layer_dimensions(
            input_dim=feature_dim,
            hidden_dim=defs.test_hidden_dimension,
            hidden_layers=defs.test_hidden_layer_count,
            output_dim=defs.test_code_length_n,
        )
        trainer = NumpyMLP(
            input_dim=feature_dim,
            hidden_dim=defs.test_hidden_dimension,
            hidden_layers=defs.test_hidden_layer_count,
            output_dim=defs.test_code_length_n,
            learning_rate=0.01,
            seed=defs.test_rng_seed,
        )
        self.assertEqual(trainer.layer_dimensions, expected_layer_dimensions)
        self.assertEqual(
            [weight.shape for weight in trainer.weights],
            list(zip(expected_layer_dimensions[:-1], expected_layer_dimensions[1:])),
        )
        features = np.zeros((defs.test_feature_builder_sample_count, feature_dim), dtype=np.float32)
        labels = np.zeros(
            (
                defs.test_feature_builder_sample_count,
                defs.test_code_length_n,
            ),
            dtype=np.float32,
        )
        loss = trainer.train_batch(features, labels)
        probabilities = trainer.predict_proba(features)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(
            probabilities.shape,
            (
                defs.test_feature_builder_sample_count,
                defs.test_code_length_n,
            ),
        )
        self.assertTrue(np.all(probabilities >= defs.binary_zero_float))
        self.assertTrue(np.all(probabilities <= defs.binary_one_float))

    def test_recovery_helpers_restore_clean_codewords_and_messages(self) -> None:
        predicted_errors = defs.test_truth_matrix.copy()
        recovered_clean = recover_clean_codewords(
            defs.test_received_codeword_matrix,
            predicted_errors,
        )
        self.assertEqual(
            exact_recovery_rate(recovered_clean, defs.test_clean_codeword_matrix),
            defs.test_expected_exact_recovery,
        )
        recovered_messages = recover_messages_from_codewords(recovered_clean, defs.test_top_k_choice_count)
        expected_messages = defs.test_clean_codeword_matrix[:, -defs.test_top_k_choice_count :]
        self.assertEqual(
            exact_recovery_rate(recovered_messages, expected_messages),
            defs.test_expected_message_recovery,
        )

    def test_codeword_validity_rate_accepts_clean_codewords(self) -> None:
        messages = sample_binary_messages(
            defs.test_feature_builder_sample_count,
            self.message_length,
            self.rng,
        )
        clean_codewords = encode_messages(messages, self.public_matrix_tail)
        self.assertEqual(
            codeword_validity_rate(clean_codewords, self.parity_check),
            defs.test_expected_exact_recovery,
        )


if __name__ == "__main__":
    unittest.main()
