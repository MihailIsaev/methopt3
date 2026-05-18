import numpy as np
import scipy
from scipy.special import expit


def _as_array(x):
    return np.asarray(x, dtype=np.float64)


def _stable_exp(values):
    return np.exp(np.clip(values, a_min=None, a_max=700.0))


class BaseSmoothOracle(object):
    """Base class for smooth function."""
    def func(self, x):
        raise NotImplementedError('Func is not implemented.')

    def grad(self, x):
        raise NotImplementedError('Grad is not implemented.')

    def hess(self, x):
        raise NotImplementedError('Hess is not implemented.')


class BaseProxOracle(object):
    """Base class for proximal h(x)-part in a composite function f(x) + h(x)."""
    def func(self, x):
        raise NotImplementedError('Func is not implemented.')

    def prox(self, x, alpha):
        raise NotImplementedError('Prox is not implemented.')


class BaseCompositeOracle(object):
    """phi(x) := f(x) + h(x), where f is a smooth part, h is a simple part."""
    def __init__(self, f, h):
        self._f = f
        self._h = h

    def func(self, x):
        return self._f.func(x) + self._h.func(x)

    def grad(self, x):
        return self._f.grad(x)

    def prox(self, x, alpha):
        return self._h.prox(x, alpha)


class BaseNonsmoothConvexOracle(object):
    """Base class for implementation of oracle for nonsmooth convex function."""
    def func(self, x):
        raise NotImplementedError('Func is not implemented.')

    def subgrad(self, x):
        raise NotImplementedError('Subgrad is not implemented.')


class L1RegOracle(BaseProxOracle):
    """
    Oracle for L1-regularizer.
        h(x) = regcoef * ||x||_1.
    """
    def __init__(self, regcoef):
        self.regcoef = regcoef

    def func(self, x):
        return self.regcoef * np.linalg.norm(x, 1)

    def prox(self, x, alpha):
        return np.sign(x) * np.maximum(np.abs(x) - alpha * self.regcoef, 0.0)

    def lmo(self, grad, radius):
        """
        Linear Minimization Oracle for L1-ball.
        Returns y_k = argmin_{||y||_1 <= R} <grad, y>
        """
        y = np.zeros_like(grad)
        idx = np.argmax(np.abs(grad))
        y[idx] = -radius * np.sign(grad[idx])
        return y


class SmoothedL1Oracle(BaseSmoothOracle):
    """
    Трек 7: Сглаженная функция Хьюбера для L1-штрафа h(x) = lambda * ||x||_1
    """
    def __init__(self, regcoef, mu):
        self.regcoef = regcoef
        self.mu = mu

    def func(self, x):
        abs_x = np.abs(x)
        mask = abs_x <= self.mu
        h_vals = np.where(mask, (x**2) / (2 * self.mu), abs_x - self.mu / 2.0)
        return self.regcoef * np.sum(h_vals)

    def grad(self, x):
        abs_x = np.abs(x)
        mask = abs_x <= self.mu
        g_vals = np.where(mask, x / self.mu, np.sign(x))
        return self.regcoef * g_vals

    def hess(self, x):
        mask = np.abs(x) <= self.mu
        diag = np.where(mask, 1.0 / self.mu, 0.0)
        return self.regcoef * np.diag(diag)


class BarrierL1Oracle(object):
    """
    Oracle for the barrier function in the inner loop of the barrier method:
    F_t(x, u) = t * (f(x) + lambda * sum(u_i)) - sum(ln(u_i - x_i)) - sum(ln(u_i + x_i))
    
    The state vector z is the concatenation of x and u: z = [x, u].
    """
    def __init__(self, smooth_oracle, lambda_reg, t):
        self.smooth_oracle = smooth_oracle
        self.lambda_reg = lambda_reg
        self.t = t

    def _split(self, z):
        n = len(z) // 2
        return z[:n], z[n:]

    def func(self, z):
        x, u = self._split(z)
        smooth_f = self.smooth_oracle.func(x)
        barrier_val = -np.sum(np.log(u - x)) - np.sum(np.log(u + x))
        return self.t * (smooth_f + self.lambda_reg * np.sum(u)) + barrier_val

    def grad(self, z):
        x, u = self._split(z)
        smooth_g = self.smooth_oracle.grad(x)
        grad_x = self.t * smooth_g + 1.0 / (u - x) - 1.0 / (u + x)
        grad_u = self.t * self.lambda_reg - 1.0 / (u - x) - 1.0 / (u + x)
        return np.concatenate([grad_x, grad_u])

    def hess(self, z):
        x, u = self._split(z)
        smooth_H = self.smooth_oracle.hess(x)
        n = len(x)
        H_xx = self.t * smooth_H + np.diag(1.0 / (u - x)**2 + 1.0 / (u + x)**2)
        H_uu = np.diag(1.0 / (u - x)**2 + 1.0 / (u + x)**2)
        H_xu = np.diag(-1.0 / (u - x)**2 + 1.0 / (u + x)**2)
        
        H = np.zeros((2*n, 2*n))
        H[:n, :n] = H_xx
        H[n:, n:] = H_uu
        H[:n, n:] = H_xu
        H[n:, :n] = H_xu
        return H


class RegressionSmoothOracle(BaseSmoothOracle):
    """Smooth Oracle for your specific regression loss function (Log-Cosh)."""
    def __init__(self, matvec_Ax, matvec_ATx, matmat_ATsA, b):
        self.matvec_Ax = matvec_Ax
        self.matvec_ATx = matvec_ATx
        self.matmat_ATsA = matmat_ATsA
        self.b = _as_array(b)

    def func(self, x):
        x = _as_array(x)
        residual = _as_array(self.matvec_Ax(x)) - self.b
        losses = np.logaddexp(residual, -residual) - np.log(2.0)
        return float(np.mean(losses))

    def grad(self, x):
        x = _as_array(x)
        residual = _as_array(self.matvec_Ax(x)) - self.b
        mean_grad = _as_array(self.matvec_ATx(np.tanh(residual))) / self.b.size
        return mean_grad

    def hess(self, x):
        x = _as_array(x)
        residual = _as_array(self.matvec_Ax(x)) - self.b
        weights = 1.0 - np.tanh(residual) ** 2
        hessian = self.matmat_ATsA(weights) / self.b.size
        if scipy.sparse.issparse(hessian):
            return hessian.toarray()
        return _as_array(hessian)


class ClassificationSmoothOracle(BaseSmoothOracle):
    """Smooth Oracle for your specific classification loss function (Exponential Loss)."""
    def __init__(self, matvec_Ax, matvec_ATx, matmat_ATsA, b):
        self.matvec_Ax = matvec_Ax
        self.matvec_ATx = matvec_ATx
        self.matmat_ATsA = matmat_ATsA
        self.b = _as_array(b)

    def func(self, x):
        x = _as_array(x)
        margins = self.b * _as_array(self.matvec_Ax(x))
        weights = _stable_exp(-margins)
        return float(np.mean(weights))

    def grad(self, x):
        x = _as_array(x)
        margins = self.b * _as_array(self.matvec_Ax(x))
        weights = _stable_exp(-margins)
        mean_grad = -_as_array(self.matvec_ATx(self.b * weights)) / self.b.size
        return mean_grad

    def hess(self, x):
        x = _as_array(x)
        margins = self.b * _as_array(self.matvec_Ax(x))
        weights = _stable_exp(-margins)
        hessian = self.matmat_ATsA(weights) / self.b.size
        if scipy.sparse.issparse(hessian):
            return hessian.toarray()
        return _as_array(hessian)


class RegressionNonsmoothOracle(BaseNonsmoothConvexOracle):
    """regression_loss + regcoef * ||x||_1."""
    def __init__(self, *args, regcoef=1.0, **kwargs):
        self.smooth = RegressionSmoothOracle(*args, **kwargs)
        self.regcoef = regcoef

    def func(self, x):
        return self.smooth.func(x) + self.regcoef * np.linalg.norm(x, 1)

    def subgrad(self, x):
        smooth_g = self.smooth.grad(x)
        subgrad_l1 = np.sign(x)
        return smooth_g + self.regcoef * subgrad_l1


class ClassificationNonsmoothOracle(BaseNonsmoothConvexOracle):
    """classification_loss + regcoef * ||x||_1."""
    def __init__(self, *args, regcoef=1.0, **kwargs):
        self.smooth = ClassificationSmoothOracle(*args, **kwargs)
        self.regcoef = regcoef

    def func(self, x):
        return self.smooth.func(x) + self.regcoef * np.linalg.norm(x, 1)

    def subgrad(self, x):
        smooth_g = self.smooth.grad(x)
        subgrad_l1 = np.sign(x)
        return smooth_g + self.regcoef * subgrad_l1


class RegressionProxOracle(BaseCompositeOracle):
    """
    Oracle for regression_loss + regcoef * ||x||_1.
    """
    def __init__(self, *args, regcoef=1.0, **kwargs):
        f = RegressionSmoothOracle(*args, **kwargs)
        h = L1RegOracle(regcoef)
        super().__init__(f, h)


class ClassificationProxOracle(BaseCompositeOracle):
    """
    Oracle for classification_loss + regcoef * ||x||_1.
    """
    def __init__(self, *args, regcoef=1.0, **kwargs):
        f = ClassificationSmoothOracle(*args, **kwargs)
        h = L1RegOracle(regcoef)
        super().__init__(f, h)


class SmoothedRegressionProxOracle(BaseSmoothOracle):
    """
    Трек 7: Гладкая версия оракула. f(x) + h_mu(x)
    """
    def __init__(self, *args, regcoef=1.0, mu=0.1, **kwargs):
        self.smooth_f = RegressionSmoothOracle(*args, **kwargs)
        self.smooth_h = SmoothedL1Oracle(regcoef, mu)

    def func(self, x):
        return self.smooth_f.func(x) + self.smooth_h.func(x)

    def grad(self, x):
        return self.smooth_f.grad(x) + self.smooth_h.grad(x)


class SmoothedClassificationProxOracle(BaseSmoothOracle):
    """
    Трек 7: Гладкая версия оракула. f(x) + h_mu(x)
    """
    def __init__(self, *args, regcoef=1.0, mu=0.1, **kwargs):
        self.smooth_f = ClassificationSmoothOracle(*args, **kwargs)
        self.smooth_h = SmoothedL1Oracle(regcoef, mu)

    def func(self, x):
        return self.smooth_f.func(x) + self.smooth_h.func(x)

    def grad(self, x):
        return self.smooth_f.grad(x) + self.smooth_h.grad(x)