import numpy as np


# Homography
def project(points, matrix):
    """Move (x, y) points with a homography: multiply, then divide by w."""
    points = np.asarray(points, np.float64)
    moved = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return moved[:, :2] / moved[:, 2:]


def normalize_points(points):
    """Center the points on (0, 0) with a mean distance of sqrt(2). Returns the points and the matrix."""
    center = points.mean(axis=0)
    distance = np.linalg.norm(points - center, axis=1).mean()
    scale = np.sqrt(2) / max(distance, 1e-12)
    matrix = np.array([[scale, 0, -scale * center[0]],
                       [0, scale, -scale * center[1]],
                       [0, 0, 1]])
    return project(points, matrix), matrix


def find_homography(source, target):
    """DLT: every pair of points gives two equations A h = 0. The answer is the last vector of the SVD."""
    source, target = np.asarray(source, np.float64), np.asarray(target, np.float64)
    if len(source) < 4 or len(source) != len(target):
        raise ValueError("A homography needs at least 4 pairs of points.")
    source, source_matrix = normalize_points(source)
    target, target_matrix = normalize_points(target)

    x, y = source.T
    u, v = target.T
    zero, one = np.zeros(len(x)), np.ones(len(x))
    first = np.column_stack((-x, -y, -one, zero, zero, zero, u * x, u * y, u))
    second = np.column_stack((zero, zero, zero, -x, -y, -one, v * x, v * y, v))
    _, _, vectors = np.linalg.svd(np.vstack((first, second)))
    normalized = vectors[-1].reshape(3, 3)

    matrix = np.linalg.inv(target_matrix) @ normalized @ source_matrix      # undo the normalization
    if abs(matrix[2, 2]) < 1e-12:
        raise ValueError("These points do not give a usable homography.")
    return matrix / matrix[2, 2]


def find_homography_ransac(source, target, threshold=2.5, max_iterations=10000, confidence=0.999, seed=0):
    """Try random groups of 4 pairs and keep the matrix that most pairs agree with."""
    source, target = np.asarray(source, np.float64), np.asarray(target, np.float64)
    rng = np.random.default_rng(seed)

    def agreeing(matrix):
        return np.linalg.norm(project(source, matrix) - target, axis=1) < threshold

    best, needed, tried = np.zeros(len(source), bool), max_iterations, 0
    while tried < needed:
        tried += 1
        sample = rng.choice(len(source), 4, replace=False)
        try:
            inliers = agreeing(find_homography(source[sample], target[sample]))
        except (ValueError, np.linalg.LinAlgError):
            continue                                                        # for example, points on one line
        if inliers.sum() > max(3, best.sum()):
            best = inliers
            # A group is good only when its 4 pairs are all right: chance = share^4.
            # Repeat until one good group is almost certain. More wrong matches need more tries.
            chance = min(best.mean() ** 4, 1 - 1e-12)
            needed = min(max_iterations, int(np.ceil(np.log(1 - confidence) / np.log(1 - chance))))
    if best.sum() < 4:
        raise ValueError("RANSAC found no homography.")

    # Fit again with all the inliers, as long as the better matrix finds more of them.
    while True:
        matrix = find_homography(source[best], target[best])
        inliers = agreeing(matrix)
        if inliers.sum() <= best.sum():
            return matrix, best
        best = inliers


# 2. Inverse warping
def bilinear(image, x, y):
    height, width = image.shape[:2]
    # A black border of one pixel on the left/top and two on the right/bottom, so no index is outside.
    padded = np.pad(image.astype(np.float64), ((1, 2), (1, 2)) + ((0, 0),) * (image.ndim - 2))
    x, y = np.clip(x, -1, width), np.clip(y, -1, height)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = x - x0, y - y0                                                   # how far from the left / top pixel
    if image.ndim == 3:
        a, b = a[..., None], b[..., None]
    row, col = y0 + 1, x0 + 1                                               # +1 because of the border
    return ((1 - a) * (1 - b) * padded[row, col] + a * (1 - b) * padded[row, col + 1]
            + (1 - a) * b * padded[row + 1, col] + a * b * padded[row + 1, col + 1])


def warp(image, matrix, size):
    """For every OUTPUT pixel, ask where it comes from in the input. size = (width, height)."""
    width, height = size
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    source = project(np.column_stack((x.ravel(), y.ravel())), np.linalg.inv(matrix))
    source = np.nan_to_num(source, nan=-1, posinf=-1, neginf=-1)
    result = bilinear(image, source[:, 0].reshape(height, width), source[:, 1].reshape(height, width))
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


# 3. Template matching /NCC
# ncc() تقارن صورتين بنفس الحجم 

def ncc(first, second):
    # نطرح المتوسط من كل pixle 
    first = first.astype(np.float64) - first.mean()                         # removes a change of brightness
    second = second.astype(np.float64) - second.mean()
    size = np.sqrt((first ** 2).sum() * (second ** 2).sum())                # removes a change of contrast
    return float((first * second).sum() / size) if size > 1e-9 else 0.0

#ssdبتقيس قديش صورتين مختلفتين عن بعض 
def ssd(first, second):
    return float(((first.astype(np.float64) - second) ** 2).sum())

#match_template()بتحسب  ال ncc عند كل موضعبالصورة 
def match_template(image, template):
    template = template.astype(np.float64) - template.mean()
    windows = np.lib.stride_tricks.sliding_window_view(image.astype(np.float64), template.shape)
    # The template has mean 0, so the mean of the window does not change this sum.
    top = np.einsum("ijkl,kl->ij", windows, template)
    count = template.size
    total = np.einsum("ijkl->ij", windows)
    squares = np.einsum("ijkl,ijkl->ij", windows, windows)
    variance = np.maximum(squares - total ** 2 / count, 0)                  # sum of (window - mean)^2
    bottom = np.sqrt(variance * (template ** 2).sum())
    return np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 1e-6)


# 4. Morphology and connected components
#slide منزيح الصورة كلها ومنقارن دفعة وحده 
def slide(image, kernel, fill, choose):
    height, width = image.shape
    rows, cols = kernel.shape
    top, left = rows // 2, cols // 2
    padded = np.pad(image, ((top, rows - 1 - top), (left, cols - 1 - left)), constant_values=fill)
    result = np.full_like(image, fill)
    for row, col in np.argwhere(kernel):
        result = choose(result, padded[row:row+height, col:col+width])
    return result

#Erosion "هل كل الجيران white? min()"
#كل pixel ابيض جاره اسود منخليه اسود
def erode(image, kernel):
    return slide(image, kernel, 255, np.minimum)

#Dilation "هل كل الجيران black? max()"
# عكس ال dilate
def dilate(image, kernel):
    return slide(image, kernel, 0, np.maximum)

def opening(image, kernel):
    # removes small white points
    return dilate(erode(image, kernel), kernel)


def closing(image, kernel):
    #fills small white points
    return erode(dilate(image, kernel), kernel)

#connected components labeling algo 
def connected_components(mask, connectivity=8):
    #تجهيز 
    before = [(0, -1), (-1, 0)] + ([(-1, -1), (-1, 1)] if connectivity == 8 else [])
    labels = np.zeros((mask.shape[0] + 1, mask.shape[1] + 2), np.int32)     # empty border: no edge checks
    parent = [0]
#in root منتاكد من اصل الرقم الي عندي
    def root(label):
        while parent[label] != label:
            parent[label] = parent[parent[label]]                           # make the next search shorter
            label = parent[label]
        return label

    # Pass 1: take the label of a neighbour that was already visited, and note the labels that touch.
    for y, x in np.argwhere(mask):
        y, x = y + 1, x + 1
        near = [root(labels[y + dy, x + dx]) for dy, dx in before if labels[y + dy, x + dx]]
        if near:
            smallest = min(near)
            for label in near:
                parent[label] = smallest
        else:
            smallest = len(parent)
            parent.append(smallest)
        labels[y, x] = smallest

    # Pass 2: replace every label with its root, and number them 1, 2, 3 ...
    roots = np.array([root(label) for label in range(len(parent))])
    # بشوف مين ضل بدون تكرار 
    names = np.unique(roots)
    #كل واحد شو ترتيبه؟ اعاده ترتيب بعد ارجاع للاصل
    labels = np.searchsorted(names, roots)[labels[1:, 1:-1]]
    return len(names), labels, np.bincount(labels.ravel(), minlength=len(names))
# بمر على كل بكسل أبيض، وبشوف جيرانه يلي مرقت عليهم:

# ما في جار مرقّم: بعطيه رقم جديد.
# في جار: بعطيه نفس رقمه.
# في جيران بأرقام مختلفة: بعطيه الأصغر، وبسجّل بالدفتر إنهم نفس القطعة.

# وبالآخر بمر مرة تانية وبوحّد الأرقام.