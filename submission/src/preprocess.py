"""Image preprocessing and region-proposal stage (MSER / sliding window)."""

import cv2


class Preprocess:
    """Lighting/noise preprocessing plus the region-proposal step."""

    def __init__(self, image_path):
        """Args:
            image_path: Path to the source image (or None, if the caller
                passes images directly to the methods below).
        """
        self.image_path = image_path
        self.mser = cv2.MSER_create()

    def read_image(self):
        """Read self.image_path.

        Returns:
            BGR image as a numpy array.
        """
        return cv2.imread(self.image_path)

    def normalize_lighting(self, image):
        """Apply CLAHE on the lightness channel to even out lighting.

        Args:
            image: BGR image as a numpy array.

        Returns:
            BGR image with normalized lighting.
        """
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def denoise(self, image):
        """Apply a small Gaussian blur to suppress sensor noise.

        Args:
            image: BGR image as a numpy array.

        Returns:
            Blurred BGR image.
        """
        return cv2.GaussianBlur(image, (3, 3), 0)

    def detect_regions(self, image=None):
        """Run MSER on the preprocessed grayscale image.

        Args:
            image: BGR image as a numpy array; defaults to self.read_image().

        Returns:
            List of (x, y, w, h) candidate digit region boxes.
        """
        if image is None:
            image = self.read_image()

        image = self.denoise(self.normalize_lighting(image))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, bboxes = self.mser.detectRegions(gray)
        return [tuple(box) for box in bboxes]

    def sliding_window_pyramid(self, image=None, window_sizes=((32, 32),), step_ratio=0.5,
                                scale_factor=1.25, min_dim=40):
        """Search fixed-size windows across an image pyramid.

        Args:
            image: BGR image as a numpy array; defaults to self.read_image().
            window_sizes: Iterable of (w, h) window sizes to search.
            step_ratio: Window stride as a fraction of window size.
            scale_factor: Downscale factor applied between pyramid levels.
            min_dim: Stop once the smaller image dimension drops below this.

        Returns:
            List of (x, y, w, h) candidate boxes in original-image coordinates.
        """
        if image is None:
            image = self.read_image()
        image = self.denoise(self.normalize_lighting(image))

        boxes = []
        scale = 1.0
        level = image
        while min(level.shape[0], level.shape[1]) >= min_dim:
            for win_w, win_h in window_sizes:
                if level.shape[0] < win_h or level.shape[1] < win_w:
                    continue
                stride_x = max(1, int(win_w * step_ratio))
                stride_y = max(1, int(win_h * step_ratio))
                for y in range(0, level.shape[0] - win_h + 1, stride_y):
                    for x in range(0, level.shape[1] - win_w + 1, stride_x):
                        boxes.append((
                            int(x / scale), int(y / scale),
                            int(win_w / scale), int(win_h / scale),
                        ))

            scale /= scale_factor
            new_w = int(image.shape[1] * scale)
            new_h = int(image.shape[0] * scale)
            if new_w < min_dim or new_h < min_dim:
                break
            level = cv2.resize(image, (new_w, new_h))

        return boxes

    def propose_regions(self, image=None, method="mser"):
        """Entry point for the region-proposal stage.

        Args:
            image: BGR image as a numpy array; defaults to self.read_image().
            method: "mser" (fast default) or "sliding_window" (exhaustive
                location+scale search via an image pyramid).

        Returns:
            List of (x, y, w, h) candidate boxes.
        """
        if method == "mser":
            return self.detect_regions(image)
        elif method == "sliding_window":
            return self.sliding_window_pyramid(image)
        else:
            raise ValueError(f"Unknown proposal method: {method}")
