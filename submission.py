# Submit this file to Gradescope
import math
from typing import Dict, List, Tuple
from collections import defaultdict

# You may use any built-in standard Python libraries
# You may NOT use any non-standard Python libraries such as numpy, scikit-learn, etc.

num_C = 7  # Represents the total number of classes
PSEUDO = 0.1  # Laplace smoothing pseudo-count


class Solution:

  def prior(self, X_train: List[List[int]], Y_train: List[int]) -> List[float]:
    """Calculate the prior probabilities of each class
    Args:
      X_train: Row i represents the i-th training datapoint  (NOT used here)
      Y_train: The i-th integer represents the class label for the i-th training datapoint
    Returns:
      A list of length num_C where num_C is the number of classes in the dataset.
      Index 0 corresponds to class label 1, index 1 to label 2, ..., index 6 to label 7.
    """
    N = len(Y_train)
    class_counts = [0] * num_C  # counts for classes 1..7 stored at indices 0..6

    for y in Y_train:
      # class labels are 1..7
      class_counts[y - 1] += 1

    denom = N + PSEUDO * num_C
    priors = [(count + PSEUDO) / float(denom) for count in class_counts]
    return priors

  def label(
    self,
    X_train: List[List[int]],
    Y_train: List[int],
    X_test: List[List[int]]
  ) -> List[int]:
    """Calculate the classification labels for each test datapoint
    Args:
      X_train: Row i represents the i-th training datapoint
      Y_train: The i-th integer represents the class label for the i-th training datapoint
      X_test: Row i represents the i-th testing datapoint
    Returns:
      A list of length M where M is the number of datapoints in the test set
    """
    if not X_train or not X_test:
      return []

    N = len(X_train)
    d = len(X_train[0])  # number of attributes (should be 17 for zoo)

    # Number of possible values for each attribute in the zoo dataset.
    # Attributes (0-based index):
    # 0: hair (0/1)
    # 1: feathers (0/1)
    # 2: eggs (0/1)
    # 3: milk (0/1)
    # 4: airborne (0/1)
    # 5: aquatic (0/1)
    # 6: predator (0/1)
    # 7: toothed (0/1)
    # 8: backbone (0/1)
    # 9: breathes (0/1)
    # 10: venomous (0/1)
    # 11: fins (0/1)
    # 12: fins? (in original data: fins, then legs)
    # 13: legs (0,2,4,5,6,8) -> 6 values
    # 14: tail (0/1)
    # 15: domestic (0/1)
    # 16: catsize (0/1)
    num_values: Dict[int, int] = {}
    for i in range(d):
      if i == 12:  # legs
        num_values[i] = 6
      else:
        num_values[i] = 2

    # Count class frequencies and feature-value frequencies per class
    class_counts = [0] * num_C  # counts for classes 1..7 stored at indices 0..6
    cond_counts: Dict[Tuple[int, int, int], int] = defaultdict(int)
    # key: (class_index, feature_index, feature_value)

    for x, y in zip(X_train, Y_train):
      c_idx = y - 1
      class_counts[c_idx] += 1
      for i, val in enumerate(x):
        cond_counts[(c_idx, i, val)] += 1

    # Compute priors with smoothing
    priors = self.prior(X_train, Y_train)

    predictions: List[int] = []
    for x in X_test:
      best_class_label = 1
      best_log_prob = None  # type: float

      # Iterate over possible classes 1..7 (indices 0..6)
      for c_idx in range(num_C):
        prior_prob = priors[c_idx]
        if prior_prob <= 0.0:
          # Should not happen with smoothing, but guard anyway
          log_prob = float("-inf")
        else:
          log_prob = math.log(prior_prob)

        count_class = class_counts[c_idx]

        # Multiply (in log-space) by conditional probabilities of each feature
        for i, val in enumerate(x):
          m = num_values[i]
          count_val = cond_counts.get((c_idx, i, val), 0)
          # P(x_i = val | y = c) with Laplace smoothing
          cond_prob = (count_val + PSEUDO) / float(count_class + PSEUDO * m)
          log_prob += math.log(cond_prob)

        # Choose class with maximum posterior probability
        if best_log_prob is None or log_prob > best_log_prob:
          best_log_prob = log_prob
          best_class_label = c_idx + 1  # convert index back to label in {1..7}

      predictions.append(best_class_label)

    return predictions
