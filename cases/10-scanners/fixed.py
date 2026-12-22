import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score

def scan(images, office):
    images = images.copy()
    if office == "Leipzig":
        images[:, 0, :] += 12
    return images

images, digit = load_digits(return_X_y=True)
images = images.reshape(-1, 8, 8)
threes, eights = images[digit == 3], images[digit == 8]

X = np.concatenate([scan(threes, "Hamburg"), scan(eights, "Leipzig"),
                    scan(threes, "Leipzig"), scan(eights, "Hamburg")])
y = np.repeat([3, 8, 3, 8], [len(threes), len(eights)] * 2)
image_number = np.tile(np.arange(len(threes) + len(eights)), 2)

model = LogisticRegression(max_iter=5000)
folds = GroupKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(model, X.reshape(-1, 64), y, groups=image_number, cv=folds)

score = scores.mean()
