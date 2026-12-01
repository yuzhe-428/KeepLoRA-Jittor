"""KeepLoRA v1 projected low-rank initialization for the Jittor dual-tower trainer."""
import jittor as jt


def thin_q(matrix):
    """Orthonormal columns for rectangular inputs, for initialization without gradients."""
    def forward(xp, data):
        q, _ = xp.linalg.qr(data["inputs"][0], mode="reduced")
        xp.copyto(data["outputs"][0], q)

    rows, cols = matrix.shape
    return jt.numpy_code([rows, min(rows, cols)], matrix.dtype, [matrix], forward).stop_grad()


def randomized_factors(matrix, rank, sketch=None):
    """Match torch.svd_lowrank(q=4*r, niter=4) for square attention projections."""
    rows, cols = matrix.shape
    if rows != cols or not 1 <= rank <= rows // 4:
        raise ValueError("Expected square projection with 4 * rank <= width")
    matrix = matrix.float32()
    if sketch is None:
        sketch = jt.randn((cols, 4 * rank), dtype="float32")
    if tuple(sketch.shape) != (cols, 4 * rank):
        raise ValueError("Gaussian sketch shape differs from (width, 4 * rank)")
    q = thin_q(matrix @ sketch.float32())
    for _ in range(4):
        q = thin_q(matrix.transpose(0, 1) @ q)
        q = thin_q(matrix @ q)
    u, s, vh = jt.linalg.svd(q.transpose(0, 1) @ matrix)
    left = q @ u[:, :rank]
    right = s[:rank].reshape(rank, 1) * vh[:rank]
    return left.stop_grad(), right.stop_grad()


class InitializedAdapter:
    def __init__(self, residual, a, b):
        self.residual = residual.detach().stop_grad()
        self.a = a.detach().stop_grad()
        self.b = b.detach().start_grad()
        self.scale = 1.0 / a.shape[1]

    def __call__(self, x):
        return ((x @ self.a) @ self.b) * self.scale

    def delta(self):
        return (self.a @ self.b).transpose(0, 1) * self.scale


def projected_init(weight_gradient, protected_basis, rank, sketch=None):
    """Takes the gradient in stored weight orientation and an input-space orthobasis."""
    with jt.no_grad():
        grad = weight_gradient.transpose(0, 1)
        if protected_basis is not None and protected_basis.shape[1]:
            basis = protected_basis.cast(grad.dtype)
            grad = grad - (basis @ basis.transpose(0, 1)) @ grad
        a, b = randomized_factors(grad, rank, sketch)
        a = a.cast(weight_gradient.dtype)
        b = b.cast(weight_gradient.dtype)
    return InitializedAdapter(grad, a, b)
