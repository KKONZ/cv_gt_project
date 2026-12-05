import cv2


class Preprocess:
    def __init__(self, image_path):
        self.image_path = image_path
        self.mser = cv2.MSER_create()

    def read_image(self):
        return cv2.imread(self.image_path)

    def detect_regions(self, image=None):
        """Run MSER on `image` (or the image at self.image_path) and return
        bounding boxes (x, y, w, h) for candidate digit regions."""
        if image is None:
            image = self.read_image()

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, bboxes = self.mser.detectRegions(gray)
        return [tuple(box) for box in bboxes]
