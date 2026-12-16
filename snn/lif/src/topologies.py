"""
Network topology for every dataset: number of inputs, neurons per hidden layer and outputs.

The networks are kept small on purpose (one hidden layer, at most about 10 neurons in total), because the same topology is
later trained with the surrogate of the IGZO neuron, where every neuron is one analog circuit. Every class gets one output
neuron; the class whose output neuron spikes most wins.
"""

# [inputs, hidden neurons, outputs] for every dataset; the key is the dataset name inside VAT_SNN/dataset/Dataset_<name>.ds
TOPOLOGIES = {
    # 6 symptoms, 2 classes, solvable with simple rules: 3 hidden neurons are enough
    "acuteinflammation": [6, 3, 2],
    # same inputs as acuteinflammation, other target, also rule based
    "acutenephritis": [6, 3, 2],
    # 9 categorical features, 2 classes, noisy: more neurons only overfit the 170 training rows
    "breastcancer": [9, 4, 2],
    # 9 ordinal features, 2 classes, malignant cells score high in almost all features
    "breastcancerwisc": [9, 4, 2],
    # 6 continuous measures, normal vs. abnormal: the decision depends on fine differences, so a few more neurons
    "vertebralcolumn2clases": [6, 6, 2],
    # 6 continuous measures, 3 classes with overlapping normal and disc hernia classes
    "vertebralcolumn3clases": [6, 7, 3],
    # time series (Dataset_har.tsds): 9 inertial channels, 6 activities; with 6 outputs the 10-neuron limit would leave
    # only 4 hidden neurons, so HAR starts with 8 (14 neurons in total)
    "har": [9, 8, 6],
}


def get_topology(name, n_feature, n_class):
    """
    Topology of a dataset, checked against the number of features and classes stored in the dataset file.

    Args:
        name: Dataset name, e.g. "vertebralcolumn3clases".
        n_feature: Number of input features of the dataset, e.g. 6.
        n_class: Number of classes of the dataset, e.g. 3.

    Returns:
        List of layer sizes, e.g. [6, 7, 3]. A copy, so changing it does not change TOPOLOGIES.

    Raises:
        AssertionError: If the topology does not fit the dataset.
    """
    # copy of the stored topology
    topology = list(TOPOLOGIES[name])
    # the first layer must take every feature
    assert topology[0] == n_feature, f"{name}: topology has {topology[0]} inputs, dataset has {n_feature} features"
    # one output neuron per class
    assert topology[-1] == n_class, f"{name}: topology has {topology[-1]} outputs, dataset has {n_class} classes"
    # the checked topology
    return topology
