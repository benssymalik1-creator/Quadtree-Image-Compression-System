"""
Assignment 2: Quadtree Compression

=== CSC148 Summer 2025 ===
Department of Mathematical and Computational Sciences,
University of Toronto Mississauga

=== Module Description ===
This module contains the test suite
"""

import pytest
from a2tree import QuadTreeNode, QuadTreeNodeEmpty, QuadTreeNodeLeaf, QuadTreeNodeInternal,QuadTree, maximum_loss

"""
Test cases
"""


def test_split_quadrants_1():
    """Test _split_quadrant with pixels represented by even columns and even rows in its matrix representation"""
    pixels = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
    expected = [[[1, 2], [5, 6]], [[3, 4], [7, 8]], [[9, 10], [13, 14]], [[11, 12], [15, 16]]]
    assert QuadTree._split_quadrants(pixels) == expected


def test_split_quadrants_2():
    """Test _split_quadrant with pixels represented by odd columns and even rows in its matrix representation"""
    pixels = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
    expected = [[[1, 2]], [[3, 4]], [[5, 6], [9, 10]], [[7, 8], [11, 12]]]
    assert QuadTree._split_quadrants(pixels) == expected


def test_split_quadrants_3():
    """Test _split_quadrant with pixels represented by even columns and odd rows in its matrix representation"""
    pixels = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
    expected = [[[1], [4]], [[2, 3], [5, 6]], [[7], [10]], [[8, 9], [11, 12]]]
    assert QuadTree._split_quadrants(pixels) == expected


def test_split_quadrants_4():
    """Test _split_quadrant with pixels represented by odd columns and odd rows in its matrix representation"""
    pixels = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]
    expected = [[[1, 2]], [[3, 4, 5]], [[6, 7], [11, 12]], [[8, 9, 10], [13, 14, 15]]]
    assert QuadTree._split_quadrants(pixels) == expected


def test_restore_from_preorder_1():
    """Test restoring a tree's structure and image representation, with all empty children, remains the same."""
    tree = QuadTree()
    root = QuadTreeNodeInternal()

    tree.width = 2
    tree.height = 2

    root.children = [QuadTreeNodeEmpty(), QuadTreeNodeEmpty(), QuadTreeNodeEmpty(), QuadTreeNodeEmpty()]
    tree.root = root

    expected_str = tree.preorder()
    restored = QuadTree.restore_from_preorder(expected_str.split(','), 2, 2)

    assert restored.preorder() == expected_str
    assert restored.convert_to_pixels() == tree.convert_to_pixels()


def test_restore_from_preorder_2():
    """Test restoring a tree's structure and image representation, with all leaf children, remains the same."""
    tree = QuadTree()
    root = QuadTreeNodeInternal()

    tree.width = 2
    tree.height = 2

    root.children = [QuadTreeNodeLeaf(1), QuadTreeNodeLeaf(2), QuadTreeNodeLeaf(3), QuadTreeNodeLeaf(4)]
    tree.root = root

    expected_str = tree.preorder()
    restored = QuadTree.restore_from_preorder(expected_str.split(','), 2, 2)

    assert restored.preorder() == expected_str
    assert restored.convert_to_pixels() == tree.convert_to_pixels()


def test_restore_from_preorder_3():
    """Test restoring a tree where each of the root's children is an internal node,
    three of which are a combination of Empty and Leaf nodes,
    and one is an internal node with all Leaf children. This test if the tree's
    structure and image representation remains the same."""

    tree = QuadTree()
    tree.width = 4
    tree.height = 4

    root = QuadTreeNodeInternal()
    tree.root = root

    child1 = QuadTreeNodeInternal()
    child1.children = [QuadTreeNodeLeaf(1), QuadTreeNodeEmpty(), QuadTreeNodeLeaf(2), QuadTreeNodeEmpty()]

    child2 = QuadTreeNodeInternal()
    child2.children = [QuadTreeNodeEmpty(), QuadTreeNodeLeaf(3),
                       QuadTreeNodeEmpty(), QuadTreeNodeLeaf(4)]

    child3 = QuadTreeNodeInternal()
    child3.children = [QuadTreeNodeLeaf(5), QuadTreeNodeLeaf(6),
                       QuadTreeNodeEmpty(), QuadTreeNodeEmpty()]

    child4 = QuadTreeNodeInternal()
    child4.children = [QuadTreeNodeLeaf(7), QuadTreeNodeLeaf(8),
                           QuadTreeNodeLeaf(9), QuadTreeNodeLeaf(10)]


    root.children = [child1, child2, child3, child4]

    expected_str = tree.preorder()
    restored = QuadTree.restore_from_preorder(expected_str.split(','), tree.width, tree.height)

    assert restored.preorder() == expected_str
    assert restored.convert_to_pixels() == tree.convert_to_pixels()


def test_maximum_loss_internal_to_leaf():
    """Test maximum_loss when original is internal and compressed is a leaf."""
    original = QuadTreeNodeInternal()
    original.children = [QuadTreeNodeLeaf(1), QuadTreeNodeLeaf(2),
        QuadTreeNodeLeaf(3), QuadTreeNodeLeaf(4)]
    original.set_standard_deviation(1.25)

    compressed = QuadTreeNodeLeaf(2)
    assert maximum_loss(original, compressed) == 1.25


def test_maximum_loss_empty_nodes():
    """Test maximum_loss when original and compressed have empty nodes."""
    original = QuadTreeNodeEmpty()
    compressed = QuadTreeNodeEmpty()
    assert maximum_loss(original, compressed) == 0.0


def test_maximum_loss_leaf_to_leaf():
    """Test maximum_loss when both original and compressed are leaves."""
    original = QuadTreeNodeLeaf(5)
    compressed = QuadTreeNodeLeaf(5)
    assert maximum_loss(original, compressed) == 0.0


def test_maximum_loss_mixed_internal():
    """Test maximum_loss when both original and compressed are internal nodes.
    Tests that standard deviation doesn’t affect loss unless compression occurs"""
    original = QuadTreeNodeInternal()
    original.children = [QuadTreeNodeLeaf(1), QuadTreeNodeLeaf(2),
                         QuadTreeNodeLeaf(3), QuadTreeNodeLeaf(4)]
    original.set_standard_deviation(1.0)

    compressed = QuadTreeNodeInternal()
    compressed.children = [QuadTreeNodeLeaf(1), QuadTreeNodeLeaf(2),
                           QuadTreeNodeLeaf(3), QuadTreeNodeLeaf(4)]
    compressed.set_standard_deviation(0.5)

    assert maximum_loss(original, compressed) == 0.0


def test_maximum_loss_mixed_internal_leaf():
    """Test maximum_loss when original has multiple internal
    children but compressed is partially compressed."""
    child2 = QuadTreeNodeInternal()
    child2.children = [QuadTreeNodeLeaf(7), QuadTreeNodeLeaf(8),
                      QuadTreeNodeLeaf(9), QuadTreeNodeLeaf(10)]
    child2.set_standard_deviation(4)

    original = QuadTreeNodeInternal()
    original.children = [QuadTreeNodeLeaf(1), child2,
                         QuadTreeNodeLeaf(3), QuadTreeNodeLeaf(4)]
    original.set_standard_deviation(2)

    compressed = QuadTreeNodeInternal()
    compressed.children = [QuadTreeNodeLeaf(1), QuadTreeNodeLeaf(6),
                           QuadTreeNodeLeaf(3), QuadTreeNodeLeaf(4)]

    assert maximum_loss(original, compressed) == 4


def test_maximum_loss_nested():
    """Test maximum_loss with nested internal nodes and partial compression."""
    child1 = QuadTreeNodeInternal()
    child1.children = [QuadTreeNodeLeaf(9), QuadTreeNodeLeaf(8),
                       QuadTreeNodeLeaf(7), QuadTreeNodeLeaf(6)]
    child1.set_standard_deviation(2.5)

    root_original = QuadTreeNodeInternal()
    root_original.children = [child1, QuadTreeNodeLeaf(2),
                              QuadTreeNodeLeaf(3), QuadTreeNodeLeaf(4)]
    root_original.set_standard_deviation(1.5)

    compressed_child1 = QuadTreeNodeLeaf(8)
    root_compressed = QuadTreeNodeInternal()
    root_compressed.children = [compressed_child1, QuadTreeNodeLeaf(2),
                                QuadTreeNodeLeaf(3), QuadTreeNodeLeaf(4)]
    root_compressed.set_standard_deviation(1.0)

    assert maximum_loss(root_original, root_compressed) == 2.5


def test_maximum_loss_deeply_nested():
    """Test maximum_loss with deeply nested internal nodes"""
    level3 = QuadTreeNodeInternal()
    level3.children = [QuadTreeNodeLeaf(5), QuadTreeNodeLeaf(12),
                       QuadTreeNodeLeaf(10), QuadTreeNodeLeaf(8)]
    level3.set_standard_deviation(3.0)

    level2 = QuadTreeNodeInternal()
    level2.children = [level3, QuadTreeNodeLeaf(20),
                       QuadTreeNodeLeaf(3), QuadTreeNodeLeaf(2)]
    level2.set_standard_deviation(2.0)

    root_original = QuadTreeNodeInternal()
    root_original.children = [level2, QuadTreeNodeLeaf(7),
                          QuadTreeNodeLeaf(9), QuadTreeNodeLeaf(4)]
    root_original.set_standard_deviation(1.5)

    compressed_level2 = QuadTreeNodeInternal()
    compressed_level2.children = [QuadTreeNodeLeaf(8), QuadTreeNodeLeaf(4),
                                  QuadTreeNodeLeaf(7), QuadTreeNodeLeaf(2)]
    compressed_level2.set_standard_deviation(2.0)

    root_compressed = QuadTreeNodeInternal()
    root_compressed.children = [compressed_level2, QuadTreeNodeLeaf(1),
                          QuadTreeNodeLeaf(2), QuadTreeNodeLeaf(3)]
    root_compressed.set_standard_deviation(1.0)

    assert maximum_loss(root_original, root_compressed) == 3.0


def test_maximum_loss_mostly_empty():
    """Test maximum_loss where all children are empty except one leaf"""
    original = QuadTreeNodeInternal()
    original.children = [QuadTreeNodeEmpty(), QuadTreeNodeEmpty(),
                         QuadTreeNodeEmpty(), QuadTreeNodeLeaf(50)]
    original.set_standard_deviation(0.0)

    compressed = QuadTreeNodeInternal()
    compressed.children = [QuadTreeNodeEmpty(), QuadTreeNodeEmpty(),
                           QuadTreeNodeEmpty(), QuadTreeNodeLeaf(50)]
    compressed.set_standard_deviation(0.0)

    assert maximum_loss(original, compressed) == 0.0


def test_tree_size_internal():
    """Test tree_size for an internal node."""
    root = QuadTreeNodeInternal()
    root.children = [QuadTreeNodeLeaf(1), QuadTreeNodeLeaf(2),
                     QuadTreeNodeLeaf(3), QuadTreeNodeLeaf(4)]
    assert root.tree_size() == 5


def test_tree_size_nested():
    """Test tree_size of a nested tree with internal
    children that are combination of empty and leaf nodes"""
    child3 = QuadTreeNodeInternal()
    child3.children = [QuadTreeNodeLeaf(1), QuadTreeNodeLeaf(2),
                      QuadTreeNodeEmpty(), QuadTreeNodeLeaf(4)]

    root = QuadTreeNodeInternal()
    root.children = [QuadTreeNodeLeaf(0), QuadTreeNodeEmpty(),
                     child3, QuadTreeNodeLeaf(5)]

    assert root.tree_size() == 9


if __name__ == '__main__':

    pytest.main(['a2test_student.py'])
