import numpy as np

from util import information_gain, hoeffding_bound, add
from c_util import matrix_information_gain


# Key Changes:
# 1. Replace binary decision assumptions with unified >= 0.5 threshold logic
# 2. Update routing, statistics collection, and prediction logic
# 3. Maintain backward compatibility for existing functionality
# 4. 🔥 ADD NAIVE BAYES SUPPORT for leaf node prediction

class Node:

    def __init__(self, delta, init_category=None, label_count=2, tau=0.03, rho=None, n_min=1, weighted_merge=False,
                 use_naive_bayes=False):
        """🔥 MODIFIED: Added use_naive_bayes parameter"""
        self.delta = delta
        self.tau = tau
        self.rho = rho
        self.n_min = n_min
        self.n_now = n_min
        self.weighted_merge = weighted_merge
        self.use_naive_bayes = use_naive_bayes  # 🔥 NEW: Flag for prediction method

        self.fracs = None
        self.init_category = init_category
        self.n_ijk = np.zeros(shape=(0, 2, label_count))
        self.tau = tau

        if init_category is not None and self.init_category.sum() != 0:
            self.category_p = self.init_category / self.init_category.sum()
        else:
            self.category_p = None
        self.split_column = None
        self.lhs = None
        self.rhs = None

    @property
    def is_leaf(self):
        return self.lhs is None

    @property
    def n_samples(self):
        if self.n_ijk.shape[0] == 0:
            return self.init_category.sum()
        return self.n_ijk[0, :, :].sum()

    @property
    def label_count(self):
        return self.n_ijk.shape[1]

    def feed(self, X, y):
        # assert(type(X) == type(y) == np.ndarray),"type(X): {} not equal type(y): {} or np.ndarray".format(type(X), type(y))
        if y.shape[0] == 0:
            return

        if not self.is_leaf:
            # MODIFIED: Use unified 0.5 threshold for routing decisions
            # Original: decision = X[:, self.split_column]
            # New: Apply 0.5 threshold to handle [0,1] continuous values
            decision = X[:, self.split_column] >= 0.5
            self.lhs.feed(X[decision, :], y[decision])
            self.rhs.feed(X[~decision, :], y[~decision])
            return

        # test if n_ijk is right size for feature_count
        if self.n_ijk.shape[0] != X.shape[1]:
            shape = (X.shape[1] - self.n_ijk.shape[0], 2, self.n_ijk.shape[2])
            appendix = np.zeros(shape=shape)
            self.n_ijk = np.append(arr=self.n_ijk, values=appendix, axis=0)

        for c in range(0, X.shape[0]):
            s = self.n_ijk.shape[0]
            # Original: self.n_ijk[range(0, s), X[c, :] * 1, np.repeat(y[c], s)] += 1
            # New: Apply 0.5 threshold to convert [0,1] values to binary decisions
            binary_decisions = (X[c, :] >= 0.5).astype(int)
            self.n_ijk[range(0, s), binary_decisions, np.repeat(y[c], s)] += 1

            self.n_now -= 1
            if self.n_now <= 1:
                self.split_if_ready()
                self.n_now = self.n_min

        self.set_category()

    def set_category(self):
        if self.n_ijk.shape[0] == 0 or self.n_ijk[0].sum() == 0:
            self.category_p = self.init_category / self.init_category.sum()
        else:
            label_count = np.sum(self.n_ijk[0, :, :], axis=0)
            if np.sum(label_count) == 0:
                raise Exception("ZERO DIVIDE in ")
            self.category_p = label_count / np.sum(label_count)

    def split_if_ready(self):
        # all information gains
        ig = matrix_information_gain(self.n_ijk)
        ranks = ig.argsort()
        ig_diff = ig[ranks[-1]] - ig[ranks[-2]]
        hoeff = hoeffding_bound(self.label_count, self.delta, self.n_samples)

        if ig_diff > hoeff or hoeff < self.tau:
            if self.n_ijk[ranks[-1], :, :].sum() == 0:
                return
            fracs = np.divide(
                self.n_ijk[ranks[-1], :, :].sum(axis=0),
                self.n_ijk[ranks[-1], :, :].sum())
            if fracs.min() > .01:
                self.split_column = ranks[-1]

                # 🔥 MODIFIED: Pass use_naive_bayes to child nodes
                self.lhs = Node(delta=self.delta, init_category=self.n_ijk[self.split_column, 1, :],
                                label_count=self.n_ijk.shape[2], tau=self.tau, rho=self.rho,
                                n_min=self.n_min, use_naive_bayes=self.use_naive_bayes)

                self.rhs = Node(delta=self.delta, init_category=self.n_ijk[self.split_column, 0, :],
                                label_count=self.n_ijk.shape[2], tau=self.tau, rho=self.rho,
                                n_min=self.n_min, use_naive_bayes=self.use_naive_bayes)

    def predict(self, x):
        return np.array([self.predict_row(xi) for xi in x])

    def predict_row(self, x):
        """🔥 MODIFIED: Support both MC and NB prediction methods"""
        if self.is_leaf:
            if self.use_naive_bayes and self.n_ijk.shape[0] > 0 and self.n_ijk.sum() > 0:
                # 🔥 NEW: Use Naive Bayes prediction
                return self._predict_naive_bayes(x)
            else:
                # 🔥 ORIGINAL: Use Majority Class prediction
                return np.argmax(self.category_p) if self.category_p is not None else None

        # MODIFIED: Use unified 0.5 threshold for prediction routing
        # Original: if x[self.split_column]:
        # New: Apply 0.5 threshold to handle [0,1] continuous values
        if x[self.split_column] >= 0.5:
            node = self.lhs
        else:
            node = self.rhs
        return node.predict_row(x)

    def _predict_naive_bayes(self, x):
        """🔥 NEW: Naive Bayes prediction method using n_ijk statistics"""
        n_classes = self.n_ijk.shape[2]

        # Handle edge cases
        if self.category_p is None or n_classes == 0:
            return 0

        log_probs = np.zeros(n_classes)

        for k in range(n_classes):
            # Prior probability P(class_k) with Laplace smoothing
            prior_prob = self.category_p[k]
            if prior_prob <= 0:
                prior_prob = 1e-10
            log_probs[k] = np.log(prior_prob)

            # Calculate conditional probabilities P(feature_i | class_k)
            for i in range(min(len(x), self.n_ijk.shape[0])):
                # Binarize feature value (consistent with DFDT threshold logic)
                feature_value = 1 if x[i] >= 0.5 else 0

                # Get statistics from n_ijk
                count_feature_class = self.n_ijk[i, feature_value, k]  # P(feature_i=value, class_k)
                count_class = np.sum(self.n_ijk[i, :, k])  # Total count for class_k on feature_i

                # Laplace smoothed conditional probability
                if count_class > 0:
                    conditional_prob = (count_feature_class + 1) / (count_class + 2)
                else:
                    conditional_prob = 0.5  # Uniform distribution as fallback

                log_probs[k] += np.log(conditional_prob)

        # Return class with highest probability
        return np.argmax(log_probs)

    def as_string(self, level=0):
        s = ""
        if self.is_leaf:
            s += "\n" + "\t" * (level + 1) + str(self.category_p)
        else:
            # MODIFIED: Display shows >= 0.5 threshold semantics
            s += "\n" + "\t" * level + "if feature[" + str(self.split_column) + "] >= 0.5"
            s += self.lhs.as_string(level + 1)
            s += "\n" + "\t" * level + "else (< 0.5)"
            s += self.rhs.as_string(level + 1)

        return s

    @property
    def size(self):
        if self.is_leaf:
            return 1
        return self.lhs.size + self.rhs.size

    """##DYNAMIC"""

    @property
    def labels(self):
        """returns summary of all labels in the leaves of current tree"""
        # TODO: if count of init samples > current samples: return init samples?
        if self.is_leaf:
            return np.sum(self.n_ijk[0, :, :], axis=0)
        else:
            return self.lhs.labels + self.rhs.labels

    def set_label_count(self, val):
        if not self.is_leaf:
            self.lhs.set_label_count(val)
            self.rhs.set_label_count(val)
            return

        if self.n_ijk.shape[2] < val:
            shape = (self.n_ijk.shape[0], 2, val - self.n_ijk.shape[2])
            appendix = np.zeros(shape=shape)
            self.n_ijk = np.append(arr=self.n_ijk, values=appendix, axis=2)

    def node_matrix(self, decision_matrix, leaves, col, decisions):
        """returns tuple with (Matrix of Node decions,pointer to nodes)"""
        if self.is_leaf:
            decision_matrix[col[0]] = decisions
            leaves.put(col[0], self)
            col[0] = col[0] + 1
            return
        else:
            dec_rhs = decisions.copy()
            dec_rhs[self.split_column] = 0
            self.rhs.node_matrix(decision_matrix, leaves, col, dec_rhs)

            dec_lhs = decisions.copy()
            dec_lhs[self.split_column] = 1
            self.lhs.node_matrix(decision_matrix, leaves, col, dec_lhs)

    def prune(self):
        if not self.lhs.is_leaf:
            self.lhs.prune()
        if not self.rhs.is_leaf:
            self.rhs.prune()

        if self.rhs.is_leaf and self.lhs.is_leaf:
            l_sum = self.lhs.n_ijk[0].sum() if self.lhs.n_ijk is not None else 0
            r_sum = self.rhs.n_ijk[0].sum() if self.rhs.n_ijk is not None else 0

            if l_sum > 10 and r_sum > 10:
                labels = add(self.lhs.n_ijk, self.rhs.n_ijk)
                eps = hoeffding_bound(label_count=labels.shape[1], delta=self.rho,
                                      n=labels[self.split_column].sum())

                # ig of this split
                ig = information_gain(labels[self.split_column, 0], labels[self.split_column, 1])

                if ig < eps:
                    # decision does not result in information gain to suffice hoeffding bound
                    # -> prune
                    self.n_ijk = labels
                    self.rhs = None
                    self.lhs = None
                    self.set_category()

    def restructure(self, A, cidx, ridx, nodes):
        """
        A: decisions per node sorted by rank
        c_idx: col index (which features
        ridx: row index (wich nodes
        nodes: pointer to all nodes
        """
        # calc ig
        labels = None
        for k in ridx:
            if labels is None or labels.shape == (0, 2, 2):
                labels = np.zeros_like(nodes[k].n_ijk)
            labels = add(labels, nodes[k].n_ijk)

        cidx = cidx[cidx < labels.shape[0]]
        ig = matrix_information_gain(labels[cidx, :, :])
        rank = np.flip(ig.argsort())

        # find all features to split in, then choose best
        A = A[:, rank]
        cidx = cidx[rank]
        if not np.any(np.all(A != -1, axis=0)):
            self.merge_nodes([nodes[i] for i in ridx], replace_self=True)
            return

        split_col = np.argwhere(np.all(A != -1, axis=0)).flatten()[0]
        self.split_column = cidx[split_col]

        # divide splits matrix into left and rigth
        left_select = A[:, split_col] == 1
        right_select = A[:, split_col] == 0
        col_select = np.delete(np.arange(0, len(cidx)), split_col)

        if sum(left_select) == 1:
            self.lhs = nodes[ridx[left_select][0]]
        else:
            if not np.any(np.all(A[left_select, :][:, col_select] != -1, axis=0)):
                self.lhs = self.merge_nodes([nodes[i] for i in ridx[left_select]])
            else:
                # 🔥 MODIFIED: Pass use_naive_bayes to new nodes
                self.lhs = Node(delta=self.delta, tau=self.tau, rho=self.rho,
                                n_min=self.n_min, use_naive_bayes=self.use_naive_bayes)
                self.lhs.restructure(A[left_select, :][:, col_select], cidx[col_select], ridx[left_select], nodes)

        if sum(right_select) == 1:
            self.rhs = nodes[ridx[right_select][0]]
        else:
            if not np.any(np.all(A[right_select, :][:, col_select] != -1, axis=0)):
                self.rhs = self.merge_nodes([nodes[i] for i in ridx[right_select]])
            else:
                # 🔥 MODIFIED: Pass use_naive_bayes to new nodes
                self.rhs = Node(delta=self.delta, tau=self.tau, rho=self.rho,
                                n_min=self.n_min, use_naive_bayes=self.use_naive_bayes)
                self.rhs.restructure(A[right_select, :][:, col_select], cidx[col_select], ridx[right_select], nodes)

    def delete(self, feature):
        if self.is_leaf:
            if self.n_ijk.shape[0] > feature:
                self.n_ijk = np.delete(self.n_ijk, feature, axis=0)
        else:
            if self.split_column == feature:
                self.merge(feature)

            if self.split_column is not None and self.split_column > feature:
                self.split_column -= 1

            if self.lhs is not None:
                self.lhs.delete(feature)
            if self.rhs is not None:
                self.rhs.delete(feature)

    def merge(self, feature):
        lhs_leaf = self.lhs.is_leaf
        rhs_leaf = self.rhs.is_leaf

        # both leaves
        if rhs_leaf and lhs_leaf:
            self.merge_nodes([self.lhs, self.rhs], replace_self=True)
        else:
            self.merge_subtrees()

    def merge_subtrees(self):
        (A, nodes) = self.decision_matrix()
        A[:, self.split_column] = -1

        features = 0
        for k in nodes.keys():
            if nodes[k].n_ijk.shape[0] == 0:
                continue
            features = max(features, nodes[k].n_ijk.shape[0])
        self.restructure(A=A, cidx=np.arange(0, features), ridx=np.arange(0, A.shape[0]), nodes=nodes)

        return True

    def merge_nodes(self, nodes, replace_self=False):
        if self.weighted_merge:
            sums = np.zeros(shape=(len(nodes)))
            for i in range(0, len(nodes)):
                if nodes[i].n_ijk.shape[0] != 0:
                    sums[i] = nodes[i].n_ijk[0].sum()
            proportions = sums / sums.sum()

        labels = np.zeros_like(nodes[0].n_ijk, dtype=float)
        for i in range(0, len(nodes)):
            if nodes[i].n_ijk.shape[0] != 0:
                if self.weighted_merge:
                    labels = add(labels, proportions[i] * nodes[i].n_ijk)
                else:
                    labels = add(labels, nodes[i].n_ijk)

        if replace_self:
            self.split_column = None
            self.lhs = None
            self.rhs = None
            self.n_ijk = labels
            if self.n_ijk.shape[0] != 0:
                self.set_category()
                self.split_if_ready()
            self.n_now = self.n_min
        else:
            if labels.shape[0] == 0:
                # 🔥 MODIFIED: Pass use_naive_bayes to new nodes
                return Node(delta=self.delta, init_category=self.init_category,
                            tau=self.tau, rho=self.rho, n_min=self.n_min,
                            use_naive_bayes=self.use_naive_bayes)

            # 🔥 MODIFIED: Pass use_naive_bayes to new nodes
            node = Node(delta=self.delta, init_category=np.sum(labels[0, :, :], axis=0),
                        tau=self.tau, rho=self.rho, n_min=self.n_min,
                        use_naive_bayes=self.use_naive_bayes)
            node.n_ijk = labels
            node.set_category()
            node.split_if_ready()
            return node

    def features(self):
        if self.is_leaf:
            return self.n_ijk.shape[0]
        return max(self.lhs.features(), self.rhs.features())

    def decision_matrix(self):
        feature_count = self.features()
        features = -np.ones((self.size, feature_count), dtype=np.dtype('int8'))
        leaves = List()

        decisions = np.full(shape=feature_count,
                            fill_value=-1, dtype=np.dtype('int8'))

        self.node_matrix(decision_matrix=features,
                         leaves=leaves, col=[0], decisions=decisions)

        return (features, leaves.get())


class Tree(Node):
    def __init__(self, delta, tau, rho, restructure_interval, n_min=1, use_naive_bayes=False):
        """🔥 MODIFIED: Added use_naive_bayes parameter"""
        super().__init__(delta=delta, tau=tau, rho=rho, n_min=n_min,
                         weighted_merge=False, use_naive_bayes=use_naive_bayes)
        self.last_restructure = restructure_interval
        self.restructure_interval = restructure_interval
        self.step = 1000

        # set of all labels to keep track of their count
        self.label_set = set()
        self.feature_count = 0

    def feed(self, X, y):
        self.feature_count = X.shape[1]
        self.label_set = set(y) | self.label_set
        if len(self.label_set) != self.label_count:
            self.set_label_count(len(self.label_set))

        count = 0
        while count + self.step < X.shape[0]:
            if self.last_restructure < 0 and self.restructure_interval != 0:
                self.restructure_tree()
            super().feed(X[count:count + self.step, :], y[count:count + self.step])
            count += self.step
            self.last_restructure -= self.step

        super().feed(X[count:, :], y[count:])
        self.last_restructure -= X.shape[0]
        return self

    def decision_matrix(self):
        features = -np.ones((super().size, self.feature_count), dtype=np.dtype('int8'))
        leaves = List()

        decisions = np.full(shape=self.feature_count,
                            fill_value=-1, dtype=np.dtype('int8'))

        super().node_matrix(decision_matrix=features,
                            leaves=leaves, col=[0], decisions=decisions)

        return (features, leaves.get())

    def restructure_tree(self):
        (A, nodes) = self.decision_matrix()
        if A.shape[0] < 2:
            return False
        features = 0
        for k in nodes.keys():
            if nodes[k].n_ijk.shape[0] == 0:
                return False
            features = max(features, nodes[k].n_ijk.shape[0])
        super().restructure(A=A, cidx=np.arange(0, features), ridx=np.arange(0, A.shape[0]), nodes=nodes)
        self.last_restructure = self.restructure_interval
        super().prune()
        return True


class List:
    def __init__(self):
        self.container = {}

    def put(self, where, what):
        self.container[where] = what

    def get(self):
        return self.container