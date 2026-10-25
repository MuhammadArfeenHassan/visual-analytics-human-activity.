"""
camera_map.py - mapping between pitch coordinates (metres) and video pixels
===========================================================================
Two cases:
  * SoccerTrack (v1) sample: a single homography from 65 pitch landmarks.
  * SoccerTrack v2: the panoramic video is stitched from several cameras, so
    it is NOT a single perspective projection (one homography explains only
    ~55% of the player positions). Instead a smooth thin-plate-spline (TPS)
    mapping is fitted from correspondences that the game-state file already
    contains:
        - every player's pitch position  <->  bottom-centre of their image box
        - the annotated pitch lines: line end points are known pitch points
          (corners of the pitch and of both penalty/goal areas, ends of the
          halfway line)
    TPS = the smoothest 2D warp through the points (it bends the minimum
    amount), and it continues linearly outside the data, so it stays stable
    at the pitch edges. Fitted both ways (pitch->image and image->pitch).

For drawing a pitch raster into the video we need, for every video pixel,
which pitch point it shows: `remap_tables` builds that lookup once (the camera
is static) for cv2.remap.
"""
import cv2
import numpy as np

try:
    from scipy.interpolate import RBFInterpolator
except ImportError:          # scipy is only needed for the TPS case
    RBFInterpolator = None


class PitchMapper:
    def __init__(self, image_size, H=None, pitch_pts=None, image_pts=None, smoothing=1.0):
        """image_size = (width, height) of the image the correspondences live in."""
        self.w, self.h = image_size
        self.H = H
        if H is None:
            self.fwd = RBFInterpolator(pitch_pts, image_pts, kernel="thin_plate_spline", smoothing=smoothing)
            self.inv = RBFInterpolator(image_pts, pitch_pts, kernel="thin_plate_spline", smoothing=smoothing)
            r = np.linalg.norm(self._chunks(self.fwd, pitch_pts) - image_pts, axis=1)
            self.fit_error_px = float(np.median(r))
        else:
            self.Hinv = np.linalg.inv(H)

    @staticmethod
    def _chunks(f, X, n=4000):
        return np.concatenate([f(X[i:i + n]) for i in range(0, len(X), n)], 0)

    def forward(self, pitch_xy):
        """pitch metres (N x 2) -> image pixels (N x 2), in the native image size."""
        P = np.asarray(pitch_xy, np.float64).reshape(-1, 2)
        if self.H is not None:
            return cv2.perspectiveTransform(P[None].astype(np.float32), self.H)[0].astype(np.float64)
        return self._chunks(self.fwd, P)

    def inverse(self, image_xy):
        Q = np.asarray(image_xy, np.float64).reshape(-1, 2)
        if self.H is not None:
            return cv2.perspectiveTransform(Q[None].astype(np.float32), self.Hinv)[0].astype(np.float64)
        return self._chunks(self.inv, Q)

    def remap_tables(self, video_w, video_h, px_per_m, step=4):
        """For every video pixel, the raster (pitch) pixel it shows -> (map_x, map_y)."""
        s = self.w / video_w                     # video pixel -> native pixel
        gx, gy = np.meshgrid(np.arange(0, video_w + step, step), np.arange(0, video_h + step, step))
        pitch = self.inverse(np.stack([gx.ravel() * s, gy.ravel() * s], 1)).reshape(gx.shape + (2,))
        mx = cv2.resize((pitch[..., 0] * px_per_m).astype(np.float32), (gx.shape[1] * step, gx.shape[0] * step),
                        interpolation=cv2.INTER_LINEAR)[:video_h, :video_w]
        my = cv2.resize((pitch[..., 1] * px_per_m).astype(np.float32), (gx.shape[1] * step, gx.shape[0] * step),
                        interpolation=cv2.INTER_LINEAR)[:video_h, :video_w]
        return mx, my
