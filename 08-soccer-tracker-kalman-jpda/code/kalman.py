"""
kalman.py - constant-velocity Kalman filter for a bounding box (written from scratch)
=====================================================================================
State      x = [cx, cy, w, h, vx, vy, vw, vh]^T   (box centre, size and their velocities)
Measurement z = [cx, cy, w, h]^T                    (a YOLO box)

    predict:  x- = F x            P- = F P F^T + Q
    project:  z^ = H x-           S  = H P- H^T + R          (innovation covariance)
    update:   K = P- H^T S^-1     x+ = x- + K nu             P+ = (I - K H) P-

The process and measurement noise are proportional to the box height (as in SORT /
DeepSORT): a player close to the camera moves more pixels per frame than a far one.

For the probabilistic association the update can take several weighted innovations
(probabilistic data association, Bar-Shalom): with association probabilities beta_j of
the gated detections and beta_0 = probability that none of them is the target,
    nu   = sum_j beta_j nu_j                                    (combined innovation)
    x+   = x- + K nu
    P+   = beta_0 P- + (1 - beta_0)(I - K H) P- + K [sum_j beta_j nu_j nu_j^T - nu nu^T] K^T
The last term inflates the covariance when the evidence is split between detections.
"""
import numpy as np

NDIM = 4


class KalmanBox:
    def __init__(self, std_pos=1 / 20, std_vel=1 / 160, std_meas=1 / 15):
        self.F = np.eye(2 * NDIM)
        for i in range(NDIM):
            self.F[i, NDIM + i] = 1.0                      # x_t = x_{t-1} + v_{t-1} (dt = 1 frame)
        self.H = np.eye(NDIM, 2 * NDIM)
        self.sp, self.sv, self.sm = std_pos, std_vel, std_meas

    # ------------------------------------------------------------------
    def initiate(self, z):
        """New track from a detection z = [cx, cy, w, h]: zero velocity, large velocity uncertainty."""
        x = np.r_[z, np.zeros(NDIM)].astype(float)
        h = z[3]
        std = [2 * self.sp * h, 2 * self.sp * h, 2 * self.sp * h, 2 * self.sp * h,
               10 * self.sv * h, 10 * self.sv * h, 10 * self.sv * h, 10 * self.sv * h]
        return x, np.diag(np.square(std))

    def Q(self, x):
        h = max(x[3], 1.0)
        std = [self.sp * h] * NDIM + [self.sv * h] * NDIM
        return np.diag(np.square(std))

    def R(self, x):
        h = max(x[3], 1.0)
        return np.diag(np.square([self.sm * h] * NDIM))

    def predict(self, x, P):
        x = self.F @ x
        P = self.F @ P @ self.F.T + self.Q(x)
        return x, P

    def project(self, x, P):
        """Predicted measurement and innovation covariance S."""
        return self.H @ x, self.H @ P @ self.H.T + self.R(x)

    def mahalanobis(self, x, P, Z):
        """Squared Mahalanobis distance of each measurement row of Z to the prediction."""
        zh, S = self.project(x, P)
        d = np.atleast_2d(Z) - zh
        Si = np.linalg.inv(S)
        return np.einsum("ij,jk,ik->i", d, Si, d), S

    def update(self, x, P, z):
        """Standard (single measurement) update."""
        zh, S = self.project(x, P)
        K = P @ self.H.T @ np.linalg.inv(S)
        x = x + K @ (z - zh)
        P = (np.eye(len(x)) - K @ self.H) @ P
        return x, P

    def pda_update(self, x, P, Z, beta, beta0):
        """Probabilistic-data-association update with weighted measurements.
        Z: (m, 4) gated detections, beta: (m,) their association probabilities,
        beta0: probability that the target produced none of them."""
        if len(Z) == 0 or beta.sum() < 1e-9:
            return x, P
        zh, S = self.project(x, P)
        K = P @ self.H.T @ np.linalg.inv(S)
        nus = np.atleast_2d(Z) - zh                    # one innovation per detection
        nu = (beta[:, None] * nus).sum(0)              # combined innovation (weighted evidence)
        x = x + K @ nu
        Pc = (np.eye(len(x)) - K @ self.H) @ P          # covariance if the association were certain
        spread = (beta[:, None, None] * np.einsum("ni,nj->nij", nus, nus)).sum(0) - np.outer(nu, nu)
        P = beta0 * P + (1 - beta0) * Pc + K @ spread @ K.T
        return x, 0.5 * (P + P.T)


def xyxy_to_z(b):
    x1, y1, x2, y2 = b[:4]
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], float)


def z_to_xyxy(z):
    cx, cy, w, h = z[:4]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
