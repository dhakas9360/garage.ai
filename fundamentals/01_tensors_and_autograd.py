"""
Step 1: PyTorch fundamentals - tensors and autograd.

Everything in deep learning boils down to two ideas:
  1. Data is stored as *tensors* (multi-dimensional arrays, like numpy arrays,
     but they can also live on a GPU and track operations done on them).
  2. Training a model means adjusting numbers (weights) to reduce a *loss*,
     and we find out which direction to adjust them in using *gradients*
     (calculus: the derivative of the loss with respect to each weight).
     PyTorch computes these gradients automatically - that's "autograd".

This file has no neural network yet. It fits a straight line (y = w*x + b)
to some data by hand, using the exact same gradient-descent mechanics that
will later train a full transformer. Understanding this small example makes
the bigger model in later files much less mysterious.
"""

import torch


def section_1_basic_tensors():
    print("\n=== 1. Basic tensors ===")
    # A tensor is just an array. This one is a 1D tensor (a vector) of 4 numbers.
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    print("x        :", x)
    print("x.shape  :", x.shape)
    print("x * 2    :", x * 2)
    print("x.mean() :", x.mean())

    # A 2D tensor (a matrix) - rows and columns, same shape you'd use for a
    # batch of examples (rows) each with several features (columns).
    m = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    print("\nmatrix m:\n", m)
    print("m.shape :", m.shape)  # (3 rows, 2 columns)


def section_2_autograd():
    print("\n=== 2. Autograd: automatic differentiation ===")
    # requires_grad=True tells PyTorch: "track every operation done to this
    # tensor, so later I can ask for the derivative (gradient) of some result
    # with respect to it."
    w = torch.tensor(3.0, requires_grad=True)

    # A toy function: loss = w^2. Its true derivative (by hand calculus) is
    # d(loss)/dw = 2w, so at w=3 the gradient should be 6.
    loss = w ** 2

    loss.backward()  # this walks backwards through the computation and fills in .grad
    print(f"w = {w.item()}, loss = w^2 = {loss.item()}")
    print(f"PyTorch computed d(loss)/dw = {w.grad.item()}  (hand calculus says 2*w = {2 * w.item()})")


def section_3_fit_a_line_with_gradient_descent():
    print("\n=== 3. Fitting a line with gradient descent ===")
    # Pretend we secretly know y = 2x + 1, and we generate some noisy data
    # from that relationship. The "model" will have to discover the 2 and
    # the 1 purely from data, using gradients - no formula given to it.
    torch.manual_seed(0)
    x = torch.linspace(-5, 5, steps=50)
    true_w, true_b = 2.0, 1.0
    noise = torch.randn(x.shape) * 0.5
    y = true_w * x + true_b + noise

    # These are the two numbers the "model" will learn. We start them off wrong
    # on purpose (w=0, b=0) and let gradient descent walk them toward the truth.
    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)

    learning_rate = 0.01
    epochs = 200

    for epoch in range(epochs):
        # Forward pass: the model's current prediction for every x.
        y_pred = w * x + b

        # Loss: how wrong the predictions are, on average (mean squared error).
        # This is the single number we are trying to make as small as possible.
        loss = ((y_pred - y) ** 2).mean()

        # Backward pass: compute d(loss)/dw and d(loss)/db.
        loss.backward()

        # Gradient descent step: nudge w and b a little bit in the direction
        # that REDUCES the loss (opposite the gradient). This must happen
        # without being tracked by autograd, hence `torch.no_grad()`.
        with torch.no_grad():
            w -= learning_rate * w.grad
            b -= learning_rate * b.grad

        # Gradients accumulate by default, so we must reset them before the
        # next iteration - a very common bug if forgotten.
        w.grad.zero_()
        b.grad.zero_()

        if epoch % 40 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:3d} | loss={loss.item():.4f} | w={w.item():.3f} | b={b.item():.3f}")

    print(f"\nLearned w={w.item():.3f}, b={b.item():.3f}  (true values were w={true_w}, b={true_b})")
    print("The model discovered the relationship purely from noisy data + gradients.")

# now will call the main funcitons , and increasign my learning curve
if __name__ == "__main__":
    section_1_basic_tensors()
    section_2_autograd()
    section_3_fit_a_line_with_gradient_descent()
