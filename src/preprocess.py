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

    def detect_regions_cascade(self, image=None, min_refine_size=20):
        """Two-pass MSER: a single full-image MSER pass can merge a tightly-
        packed digit sequence (e.g. digits painted directly on siding,
        closely stacked vertically) into one combined blob instead of
        separate per-digit regions, because the whole scene's scale/contrast
        range dominates - confirmed empirically (a real "1621" address
        sequence came back as one box covering all four digits). For each
        first-pass candidate region big enough to plausibly contain more
        than one digit, crop it out and re-run MSER (with its own local
        CLAHE/denoise, not the whole image's) on just that sub-image, where
        it has a much better shot at separating individual digits. Returns
        the union of first-pass boxes and refined sub-boxes (translated back
        to original-image coordinates) - downstream confidence filtering and
        NMS sort out which survive, same as any other proposal method."""
        if image is None:
            image = self.read_image()
        coarse_boxes = self.detect_regions(image)
        img_h, img_w = image.shape[:2]

        all_boxes = list(coarse_boxes)
        for x, y, w, h in coarse_boxes:
            if w < min_refine_size or h < min_refine_size:
                continue
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(img_w, x + w), min(img_h, y + h)
            sub = image[y0:y1, x0:x1]
            if sub.size == 0:
                continue
            for sx, sy, sw, sh in self.detect_regions(sub):
                all_boxes.append((sx + x0, sy + y0, sw, sh))
        return all_boxes

    def propose_regions(self, image=None, method="mser"):
        """Single entry point for the region-proposal stage, kept separate from
        classification. `method` is "mser" (fast default), "sliding_window"
        (exhaustive location+scale search via an image pyramid), or
        "mser_cascade" (two-pass MSER, see detect_regions_cascade - slower,
        but recovers tightly-packed/merged digit sequences plain MSER
        returns as a single blob)."""
        if method == "mser":
            return self.detect_regions(image)
        elif method == "mser_cascade":
            return self.detect_regions_cascade(image)
        elif method == "sliding_window":
            return self.sliding_window_pyramid(image)
        else:
            raise ValueError(f"Unknown proposal method: {method}")
