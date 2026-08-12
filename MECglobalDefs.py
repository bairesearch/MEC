import numpy as np
from MECglobalDefsDemo import *
#from MECglobalDefsStandard import *

application_description = (
    "Research-safe demo of sparse-error recovery on a systematic linear "
    "code. This is intentionally not a Classic McEliece implementation and does "
    "not accept real public keys."
)

argument_name_code_length = "--n"
argument_name_field_degree = "--m"
argument_name_errors_per_sample = "--t"
argument_name_train_samples = "--train-samples"
argument_name_validation_samples = "--val-samples"
argument_name_test_samples = "--test-samples"
argument_name_hidden_dimension = "--hidden-dim"
argument_name_hidden_layers = "--hidden-layers"
argument_name_epoch_count = "--epochs"
argument_name_batch_size = "--batch-size"
argument_name_learning_rate = "--learning-rate"
argument_name_matrix_mode = "--matrix-mode"
argument_name_backend = "--backend"
argument_name_device = "--device"
argument_name_seed = "--seed"

help_code_length = "code length n."
help_field_degree = "field degree m. The syndrome length is derived as m * t."
help_errors_per_sample = "error weight t."
help_hidden_dimension = "Width of each hidden layer."
help_hidden_layers = "Number of hidden ReLU layers."
help_backend = "Use the local NumPy trainer or optional PyTorch trainer."
help_device = "Used only when the torch backend is active."
help_matrix_mode = (
    "Choose an easy or hard systematic public matrix. "
    "When auto is used, the demo defaults to a random public matrix."
)

default_code_length = current_code_length
default_field_degree = current_field_degree
default_errors_per_sample = current_errors_per_sample
#default_syndrome_length = current_field_degree * current_errors_per_sample	#calculated later by compute_syndrome_length
#default_message_length = current_code_length - current_syndrome_length	#calculated later by compute_message_length
default_train_samples = current_train_samples
default_validation_samples = current_validation_samples
default_test_samples = current_test_samples
default_hidden_dimension = current_hidden_dimension
default_hidden_layers = current_hidden_layers
default_epoch_count = current_epoch_count
default_batch_size = current_batch_size
default_learning_rate = current_learning_rate
default_seed = current_seed

matrix_mode_auto = "auto"
matrix_mode_identity = "identity"
matrix_mode_random = "random"
matrix_mode_choices = (
    matrix_mode_auto,
    matrix_mode_identity,
    matrix_mode_random,
)

backend_auto = "auto"
backend_numpy = "numpy"
backend_torch = "torch"
backend_choices = (
    backend_auto,
    backend_numpy,
    backend_torch,
)

device_auto = "auto"
device_cpu = "cpu"
device_cuda = "cuda"
device_choices = (
    device_auto,
    device_cpu,
    device_cuda,
)

zero_count = 0
one_count = 1
binary_upper_bound_exclusive = 2
minimum_positive_sample_count = one_count
minimum_allowed_error_count = one_count
minimum_hidden_dimension = one_count
minimum_hidden_layer_count = one_count
first_index = zero_count
second_index = one_count
process_exit_success_code = zero_count

binary_zero_integer = zero_count
binary_one_integer = one_count
binary_zero_float = 0.0
binary_one_float = 1.0

he_initialization_numerator = 2.0
sigmoid_clip_minimum = -40.0
sigmoid_clip_maximum = 40.0
binary_cross_entropy_epsilon = 1e-7
relu_floor_value = 0.0
minimum_column_degree = 1.0
training_seed_offset = one_count

epoch_display_width = 2
loss_display_decimal_places = 4
metric_display_decimal_places = 3
example_probability_round_digits = 4
json_indent_spaces = 2

argument_validation_message_t_range = "--t must be positive and less than --n."
argument_validation_message_syndrome_length_range = (
    "--m * t must be less than --n so the message length stays positive."
)
argument_validation_message_dataset_sizes = "All dataset sizes must be positive."
argument_validation_message_field_degree_positive = "--m must be positive."
argument_validation_message_hidden_dimension_positive = "--hidden-dim must be positive."
argument_validation_message_hidden_layers_positive = "--hidden-layers must be positive."
torch_backend_missing_message = (
    "The torch backend was requested, but PyTorch is not installed. "
    "Use --backend numpy locally or install a CUDA-enabled PyTorch build on Linux."
)
cuda_unavailable_message = "CUDA was requested, but torch.cuda.is_available() returned False."

step_number_construct_public_matrix = 1
step_number_generate_messages_and_codewords = 2
step_number_inject_errors_and_compute_syndromes = 3
step_number_build_input_features = 4
step_number_select_training_backend = 5
step_number_train_neural_network = 6
step_number_decode_held_out_samples = 7
step_number_verify_recovered_codewords = 8
step_number_show_worked_example = 9

step_title_construct_public_matrix = "Construct a public matrix and parity-check matrix"
step_title_generate_messages_and_codewords = "Generate messages and clean codewords"
step_title_inject_errors_and_compute_syndromes = "Inject sparse errors and compute syndromes"
step_title_build_input_features = "Build features from the observed noisy words"
step_title_select_training_backend = "Select a training backend"
step_title_train_neural_network = "Train a neural network to score each error position"
step_title_decode_held_out_samples = "Decode held-out samples with top-k selection"
step_title_verify_recovered_codewords = "Verify the recovered clean codewords and messages"
step_title_show_worked_example = "Show one worked example"

step_detail_construct_public_matrix = (
    "Build a systematic public matrix T and the corresponding parity-check "
    "matrix H = [I | T]. This mirrors the shape of the official encode step "
    "without implementing real Goppa-field arithmetic."
)
step_detail_generate_messages_and_codewords = (
    "Sample random messages and encode them into clean codewords inside "
    "the systematic code."
)
step_detail_inject_errors_and_compute_syndromes = (
    "Add a sparse binary error vector to each clean codeword and compute the "
    "syndrome of the received word."
)
step_detail_build_input_features = (
    "Concatenate the observed noisy codeword, the syndrome bits, and simple "
    "per-position evidence derived from unsatisfied checks."
)
step_detail_select_training_backend = (
    "Use NumPy on CPU by default. If PyTorch is installed, the same script "
    "can switch to torch and CUDA on Ubuntu."
)
step_detail_train_neural_network = (
    "The model outputs one probability per bit position. Higher values mean "
    "the model believes that position is part of the sparse error vector."
)
step_detail_decode_held_out_samples = (
    "Take the highest-scoring t positions for each sample to form a complete "
    "predicted sparse error vector."
)
step_detail_verify_recovered_codewords = (
    "Remove the predicted errors from the received word, check whether the "
    "result is a valid codeword, and read back the systematic message bits."
)
step_detail_show_worked_example = (
    "Display a held-out sample with its true message, observed noisy word, "
    "predicted error positions, and recovered message."
)

test_rng_seed = 3
test_code_length_n = 12
test_field_degree_m = 3
test_error_weight_t = 2
test_syndrome_length = test_field_degree_m * test_error_weight_t
test_message_length = test_code_length_n - test_syndrome_length
test_weight_check_sample_count = 32
test_feature_builder_sample_count = 4
test_top_k_choice_count = 2
test_expected_exact_recovery = binary_one_float
test_expected_message_recovery = binary_one_float
test_identity_mode_expected_message_length = test_message_length
test_hidden_dimension = 5
test_hidden_layer_count = 3

test_top_k_probabilities = np.array(
    ((0.1, 0.9, 0.2, 0.8),),
    dtype=np.float32,
)
test_truth_matrix = np.array(
    (
        (1.0, 0.0, 1.0, 0.0),
        (0.0, 1.0, 0.0, 1.0),
    ),
    dtype=np.float32,
)
test_clean_codeword_matrix = np.array(
    (
        (1.0, 0.0, 1.0, 0.0),
        (0.0, 1.0, 0.0, 1.0),
    ),
    dtype=np.float32,
)
test_received_codeword_matrix = np.array(
    (
        (0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
    ),
    dtype=np.float32,
)
