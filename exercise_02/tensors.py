"""
Exercise 02 - Tensors and Tensor Operations
============================================
Solve each task below. Run this script to verify your solutions:
    python tensors.py
"""

import torch


# ===========================================================================
# Task 1: Tensor Creation and Inspection
# ===========================================================================
# Create a random tensor of shape (2, 3, 224, 224) — simulating a batch
# of 2 RGB images of size 224x224.
# Print its shape, dtype, and device.
#
# Hint: torch.randn() creates a tensor with random values from a
# normal distribution. Pass the dimensions as arguments.

tensor = torch.randn(2, 3, 224, 224)

print("Shape:", tensor.shape)
print("Dtype:", tensor.dtype)
print("Device:", tensor.device)

# ===========================================================================
# Task 2: Device Transfer
# ===========================================================================
# Move the tensor from Task 1 to GPU (if available).
# Print the device before and after the transfer.
#
# Step 1: Check if CUDA is available using torch.cuda.is_available().
# Step 2: Move the tensor using .to('cuda').
# Step 3: Print the .device attribute to confirm.

print("Device before transfer:", tensor.device)

device = "cuda" if torch.cuda.is_available() else "cpu"
tensor = tensor.to(device)

print("Device after transfer:", tensor.device)

# ===========================================================================
# Task 3: Indexing and Slicing
# ===========================================================================
# Create a random tensor of shape (8, 3, 32, 32) — a batch of 8 images.
#
# Step 1: Extract the 5th image from the batch. Remember that Python
#         indexing starts at 0, so the 5th image is at index 4.
#         Print its shape — should be (3, 32, 32).
#
# Step 2: Extract only the green channel (index 1) of that image.
#         Print its shape — should be (32, 32).

images = torch.randn(8, 3, 32, 32)
fifth_image = images[4]
print("5th image shape:", fifth_image.shape)

green_channel = fifth_image[1]
print("Green channel shape:", green_channel.shape)

# ===========================================================================
# Task 4: Permute — HWC to CHW
# ===========================================================================
# Create a random tensor of shape (64, 64, 3) representing an image
# in HWC format (Height, Width, Channels).
#
# Step 1: Convert to PyTorch's CHW format using .permute().
#         You need to reorder dimensions: dim 2 → 0, dim 0 → 1, dim 1 → 2.
# Step 2: Print both shapes to confirm (64, 64, 3) → (3, 64, 64).

hwc_image = torch.randn(64, 64, 3)
chw_image = hwc_image.permute(2, 0, 1)

print("HWC shape:", hwc_image.shape)
print("CHW shape:", chw_image.shape)

# ===========================================================================
# Task 5: Squeeze and Unsqueeze
# ===========================================================================
# a) Create a tensor of shape (3, 128, 128) representing a single image.
#    Add a batch dimension at position 0 using .unsqueeze().
#    Print the shape — should be (1, 3, 128, 128).
#
# b) Remove the batch dimension using .squeeze() and verify you get
#    back to (3, 128, 128).
#
# This pattern is common: models expect batched input [B, C, H, W],
# so a single image needs unsqueeze before passing through.

image = torch.randn(3, 128, 128)
batched_image = image.unsqueeze(0)
print("Image with batch dimension:", batched_image.shape)

image_again = batched_image.squeeze(0)
print("Image after squeezing:", image_again.shape)

# ===========================================================================
# Task 6: Reshaping — Flatten
# ===========================================================================
# Create a random tensor of shape (4, 16, 8, 8) — simulating a batch
# of 4 feature maps with 16 channels and 8x8 spatial dimensions.
#
# Flatten each sample so the result has shape (4, 1024).
# Note: 16 * 8 * 8 = 1024.
#
# Use .view() or .reshape(). The batch dimension (4) stays, everything
# else gets flattened into one dimension. You can pass -1 to let
# PyTorch infer the flattened size automatically.

feature_maps = torch.randn(4, 16, 8, 8)
flattened_features = feature_maps.reshape(4, -1)
print("Flattened feature shape:", flattened_features.shape)

# ===========================================================================
# Task 7: Basic Math
# ===========================================================================
# a) Create two random tensors of shape (3, 3).
#    Compute their element-wise product (use * operator) and their
#    matrix product (use @ operator). Print both results.
#
# b) Create a random tensor of shape (4, 3, 32, 32).
#    Compute the mean pixel value across the batch dimension (dim=0).
#    Print the resulting shape — should be (3, 32, 32).
#    This is how dataset mean is computed for normalization.

matrix_a = torch.randn(3, 3)
matrix_b = torch.randn(3, 3)

elementwise_product = matrix_a * matrix_b
matrix_product = matrix_a @ matrix_b

print("Element-wise product:\n", elementwise_product)
print("Matrix product:\n", matrix_product)

pixel_batch = torch.randn(4, 3, 32, 32)
mean_pixels = pixel_batch.mean(dim=0)
print("Mean pixel shape:", mean_pixels.shape)
