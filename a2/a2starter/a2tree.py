"""
Assignment 2: Quadtree Compression

=== CSC148 Summer 2025 ===
Department of Mathematical and Computational Sciences,
University of Toronto Mississauga

=== Module Description ===
This module contains classes implementing the quadtree.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import List, Tuple, Optional


# No other imports allowed


def mean_and_count(matrix: List[List[int]]) -> Tuple[float, int]:
    """
    Returns the average of the values in a 2D list
    Also returns the number of values in the list
    """
    total = 0
    count = 0
    for row in matrix:
        for v in row:
            total += v
            count += 1
    return total / count, count


def standard_deviation_and_mean(matrix: List[List[int]]) -> Tuple[float, float]:
    """
    Return the standard deviation and mean of the values in <matrix>

    https://en.wikipedia.org/wiki/Root-mean-square_deviation

    Note that the returned average is a float.
    It may need to be rounded to int when used.
    """
    avg, count = mean_and_count(matrix)
    total_square_error = 0
    for row in matrix:
        for v in row:
            total_square_error += ((v - avg) ** 2)
    return math.sqrt(total_square_error / count), avg


class QuadTreeNode:
    """
    Base class for a node in a quad tree
    """

    def __init__(self) -> None:
        pass

    def tree_size(self) -> int:
        """
        Return the size of the node
        """
        raise NotImplementedError

    def convert_to_pixels(self, width: int, height: int) -> List[List[int]]:
        """
        Return the pixels represented by a given node as a 2D list
        """
        raise NotImplementedError

    def preorder(self) -> str:
        """
        Return a string representing the preorder traversal or the tree rooted
        at this node.
        """
        raise NotImplementedError


class QuadTreeNodeEmpty(QuadTreeNode):
    """
    An empty node represents an area with no pixels included
    """

    def __init__(self) -> None:
        super().__init__()

    def tree_size(self) -> int:
        """
        Note: An empty node still counts as 1 node in the quad tree
        """
        return 1

    def convert_to_pixels(self, width: int, height: int) -> List[List[int]]:
        """
        Convert to a properly formatted empty list
        """
        # Note: Normally, this method should return an empty list or a list of
        # empty lists. However, when the tree is mirrored, this returned list
        # might not be empty and may contain the value 255 in it. This will
        # cause the decompressed image to have unexpected white pixels.
        # You may ignore this caveat for the purpose of this assignment.
        return [[255] * width for _ in range(height)]

    def preorder(self) -> str:
        """
        The letter E represents an empty node
        """
        return 'E'


class QuadTreeNodeLeaf(QuadTreeNode):
    """
    A leaf node in the quad tree could be a single pixel or an area in which
    all pixels have the same colour (indicated by self.value).
    """

    value: int  # the colour value of the node

    def __init__(self, value: int) -> None:
        super().__init__()
        assert isinstance(value, int)
        self.value = value

    def tree_size(self) -> int:
        """
        Return the size of the subtree rooted at this node
        """
        return 1

    def convert_to_pixels(self, width: int, height: int) -> List[List[int]]:
        """
        Return the pixels represented by this node as a 2D list

        >>> sample_leaf = QuadTreeNodeLeaf(5)
        >>> sample_leaf.convert_to_pixels(2, 2)
        [[5, 5], [5, 5]]
        """
        lst = []
        for _ in range(height):
            lst.append([self.value] * width)
        return lst

    def preorder(self) -> str:
        """
        A leaf node is represented by an integer value in the preorder string
        """
        return str(self.value)


class QuadTreeNodeInternal(QuadTreeNode):
    """
    An internal node is a non-leaf node, which represents an area that will be
    further divided into quadrants (self.children).

    The four quadrants must be ordered in the following way in self.children:
    bottom-left, bottom-right, top-left, top-right

    (List indices increase from left to right, bottom to top)

    Representation Invariant:
    - len(self.children) == 4
    """
    children: List[Optional[QuadTreeNode]]
    _standard_deviation: float

    def __init__(self) -> None:
        """
        Order of children: bottom-left, bottom-right, top-left, top-right
        """
        super().__init__()

        # Length of self.children must be always 4.
        self.children = [None, None, None, None]
        self._standard_deviation = 0.0

    def tree_size(self) -> int:
        """
        The size of the subtree rooted at this node.

        This method returns the number of nodes that are in this subtree,
        including the root node.
        """
        count = 1
        for child in self.children:
            count += child.tree_size()
        return count

    def convert_to_pixels(self, width: int, height: int) -> List[List[int]]:
        """
        Return the pixels represented by this node as a 2D list.

        You'll need to recursively get the pixels for the quadrants and
        combine them together.

        Make sure you get the sizes (width/height) of the quadrants correct!
        Read the docstring for split_quadrants() for more info.
        """
        smaller_height = height // 2
        smaller_width = width // 2
        bigger_height = height - smaller_height
        bigger_width = width - smaller_width

        bottom_left = self.children[0].convert_to_pixels(smaller_width,
                                                         smaller_height)
        bottom_right = self.children[1].convert_to_pixels(bigger_width,
                                                          smaller_height)
        top_left = self.children[2].convert_to_pixels(smaller_width,
                                                      bigger_height)
        top_right = self.children[3].convert_to_pixels(bigger_width,
                                                       bigger_height)

        lst = []
        for i in range(smaller_height):
            lst.append(bottom_left[i] + bottom_right[i])
        for i in range(bigger_height):
            lst.append(top_left[i] + top_right[i])
        return lst

    def preorder(self) -> str:
        """
        Return a string representing the preorder traversal or the tree rooted
        at this node. See the docstring of the preorder() method in the
        QuadTree class for more details.

        An internal node is represented by an empty string in the preorder
        string.
        """
        s = ","
        for child in self.children:
            s += child.preorder() + ','
        return s[:-1]

    def restore_from_preorder(self, lst: List[str], start: int) -> int:
        """
        Restore subtree from preorder list <lst>, starting at index <start>
        Return the number of entries used in the list to restore this subtree
        """
        # This assert will help you find errors.
        # Since this is an internal node, the first entry to restore should
        # be an empty string
        assert lst[start] == ''
        count = 1
        for i in range(4):
            value = lst[start + count]
            if value.isdigit():
                self.children[i] = QuadTreeNodeLeaf(int(value))
                count += 1
            elif value == 'E':
                self.children[i] = QuadTreeNodeEmpty()
                count += 1
            else:
                temp = QuadTreeNodeInternal()
                curr = temp.restore_from_preorder(lst, start + count)
                self.children[i] = temp
                count += curr
        return count

    def mirror(self) -> None:
        """
        Mirror the bottom half of the image represented by this tree over
        the top half

        Example:
            Original Image
            1 2
            3 4

            Mirrored Image
            3 4 (this row is flipped upside down)
            3 4

        See the assignment handout for a visual example.
        """
        bottom_left = self.children[0]
        bottom_right = self.children[1]

        top_left = deepcopy(bottom_left)
        top_right = deepcopy(bottom_right)

        self._flip(top_left)
        self._flip(top_right)

        self.children[2], self.children[3] = top_left, top_right

    def _flip(self, root: QuadTreeNodeInternal) -> None:
        """
        Helper function that recursively flips
        the given node up-side down if found
        to be an Internal Node
        """
        root.children[0], root.children[2] = root.children[2], root.children[0]
        root.children[1], root.children[3] = root.children[3], root.children[1]

        for child in root.children:
            if isinstance(child, QuadTreeNodeInternal):
                self._flip(child)

    def set_standard_deviation(self, value: float) -> None:
        """Helper function that sets the standard deviation for this node."""
        self._standard_deviation = value

    def get_standard_deviation(self) -> float:
        """Helper function that returns the standard
        deviation stored in this node. This was added to be used for the
        maximum_loss function."""
        return self._standard_deviation


class QuadTree:
    """
    The class for the overall quadtree
    """

    loss_level: float
    height: int
    width: int
    root: Optional[QuadTreeNode]  # safe to assume root is an internal node

    def __init__(self, loss_level: int = 0) -> None:
        """
        Precondition: the size of <pixels> is at least 1x1
        """
        self.loss_level = float(loss_level)
        self.height = -1
        self.width = -1
        self.root = None

    def build_quad_tree(self, pixels: List[List[int]],
                        mirror: bool = False) -> None:
        """
        Build a quad tree representing all pixels in <pixels>
        and assign its root to self.root

        <mirror> indicates whether the compressed image should be mirrored.
        See the assignment handout for examples of how mirroring works.
        """
        # print('building_quad_tree...')
        self.height = len(pixels)
        self.width = len(pixels[0])
        self.root = self._build_tree_helper(pixels)
        if mirror:
            self.root.mirror()
        return

    def _build_tree_helper(self, pixels: List[List[int]]) -> QuadTreeNode:
        """
        Build a quad tree representing all pixels in <pixels>
        and return the root

        Note that self.loss_level should affect the building of the tree.
        This method is where the compression happens.

        IMPORTANT: the condition for compressing a quadrant is the standard
        deviation being __LESS THAN OR EQUAL TO__ the loss level. You must
        implement this condition exactly; otherwise, you could fail some
        test cases unexpectedly.
        """
        if pixels in ([[]], []):
            return QuadTreeNodeEmpty()

        elif standard_deviation_and_mean(pixels)[0] <= self.loss_level:
            value = round(mean_and_count(pixels)[0])
            root = QuadTreeNodeLeaf(value)

        else:
            root = QuadTreeNodeInternal()
            subquadrants = self._split_quadrants(pixels)
            root.children = []
            for subquadrant in subquadrants:
                root.children.append(self._build_tree_helper(subquadrant))

        if isinstance(root, QuadTreeNodeInternal):
            root.set_standard_deviation(standard_deviation_and_mean(pixels)[0])
        return root

    @staticmethod
    def _split_quadrants(pixels: List[List[int]]) -> List[List[List[int]]]:
        """
        Precondition: size of <pixels> is at least 1x1
        Returns a list of four lists of lists, correspoding to the quadrants in
        the following order: bottom-left, bottom-right, top-left, top-right

        IMPORTANT: when dividing an odd number of entries, the smaller half
        must be the left half or the bottom half, i.e., the half with lower
        indices.

        Postcondition: the size of the returned list must be 4

        >>> example = QuadTree(0)
        >>> example._split_quadrants([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        [[[1]], [[2, 3]], [[4], [7]], [[5, 6], [8, 9]]]
        """
        height = len(pixels)
        width = len(pixels[0])
        first_half_height = height // 2
        first_half_width = width // 2

        bottom_left = []
        bottom_right = []
        for row in pixels[:first_half_height]:
            bottom_left.append(row[:first_half_width])
            bottom_right.append(row[first_half_width:])

        top_left = []
        top_right = []
        for row in pixels[first_half_height:]:
            top_left.append(row[:first_half_width])
            top_right.append(row[first_half_width:])

        return [bottom_left, bottom_right, top_left, top_right]

    def tree_size(self) -> int:
        """
        Return the number of nodes in the tree, including all Empty, Leaf, and
        Internal nodes.
        """
        return self.root.tree_size()

    def convert_to_pixels(self) -> List[List[int]]:
        """
        Return the pixels represented by this tree as a 2D matrix
        """
        return self.root.convert_to_pixels(self.width, self.height)

    def preorder(self) -> str:
        """
        return a string representing the preorder traversal of the quadtree.
        The string is a series of entries separated by comma (,).
        Each entry could be one of the following:
        - empty string '': represents a QuadTreeNodeInternal
        - string of an integer value such as '5': represents a QuadTreeNodeLeaf
        - string 'E': represents a QuadTreeNodeEmpty

        For example, consider the following tree with a root and its 4 children
                __      Root       __
              /      |       |        \
            Empty  Leaf(5), Leaf(8), Empty

        preorder() of this tree should return exactly this string: ",E,5,8,E"

        (Note the empty-string entry before the first comma)
        """
        return self.root.preorder()

    @staticmethod
    def restore_from_preorder(lst: List[str],
                              width: int, height: int) -> QuadTree:
        """
        Restore the quad tree from the preorder list <lst>
        The preorder list <lst> is the preorder string split by comma

        Precondition: the root of the tree must be an internal node (non-leaf)
        """
        tree = QuadTree()
        tree.width = width
        tree.height = height
        tree.root = QuadTreeNodeInternal()
        tree.root.restore_from_preorder(lst, 0)
        return tree


def maximum_loss(original: QuadTreeNode, compressed: QuadTreeNode) -> float:
    """
    Given an uncompressed image as a quad tree and the compressed version,
    return the maximum loss across all compressed quadrants.

    Precondition: original.tree_size() >= compressed.tree_size()

    Note: original, compressed are the root nodes (QuadTreeNode) of the
    trees, *not* QuadTree objects

    >>> pixels = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    >>> orig, comp = QuadTree(0), QuadTree(2)
    >>> orig.build_quad_tree(pixels)
    >>> comp.build_quad_tree(pixels)
    >>> maximum_loss(orig.root, comp.root)
    1.5811388300841898
    """

    if (isinstance(original, QuadTreeNodeInternal)
            and isinstance(compressed, QuadTreeNodeLeaf)):
        return original.get_standard_deviation()

    elif (isinstance(original, QuadTreeNodeInternal)
          and isinstance(compressed, QuadTreeNodeInternal)):
        maximum = 0.0
        for i in range(4):
            curr = maximum_loss(original.children[i], compressed.children[i])
            if curr > maximum:
                maximum = curr
        return maximum

    return 0.0


if __name__ == '__main__':
    import doctest

    doctest.testmod()

    import python_ta

    python_ta.check_all(config={
        'allowed-import-modules': [
            'python_ta', 'typing', 'doctest', 'math', 'copy', '__future__'
        ],
        'disable': ['E9955', 'E9951']
    })
