import cv2


class Preprocess:
    def __init__(self, image_path):
        self.image_path = image_path
        self.mser = cv2.MSER_create()

    def read_image(self):
        return cv2.imread(self.image_path)

    def normalize_lighting(self, image):
        """CLAHE on the lightness channel, to even out varying lighting conditions."""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def denoise(self, image):
        """Cheap Gaussian-noise suppression. A small kernel keeps digit edges sharp
        enough for MSER/sliding-window proposal while still smoothing sensor noise."""
        return cv2.GaussianBlur(image, (3, 3), 0)

    def detect_regions(self, image=None):
        """Run MSER on `image` (or the image at self.image_path) and return
        bounding boxes (x, y, w, h) for candidate digit regions."""
        if image is None:
            image = self.read_image()

        image = self.denoise(self.normalize_lighting(image))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, bboxes = self.mser.detectRegions(gray)
        return [tuple(box) for box in bboxes]

    def sliding_window_pyramid(self, image=None, window_sizes=((32, 32),), step_ratio=0.5,
                                scale_factor=1.25, min_dim=40):
        """Search for digit-sized windows across an image pyramid, for explicit
        location invariance (every position gets searched) and scale invariance
        (every pyramid level gets searched). Returns bounding boxes (x, y, w, h)
        in original-image coordinates."""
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
        """Single entry point for the region-proposal stage, kept separate from
        classification. `method` is "mser" (fast default) or "sliding_window"
        (exhaustive location+scale search via an image pyramid)."""
        if method == "mser":
            return self.detect_regions(image)
        elif method == "sliding_window":
            return self.sliding_window_pyramid(image)
        else:
            raise ValueError(f"Unknown proposal method: {method}")
