import unittest

from intervals import subtract, total_length


class IntervalTest(unittest.TestCase):
    def test_total_length(self):
        self.assertEqual(total_length([(0, 3), (5, 8)]), 6)
        self.assertEqual(total_length([(0, 3), (2, 8)]), 8)

    def test_subtract(self):
        self.assertEqual(subtract((0, 10), [(2, 4)]), [(0, 2), (4, 10)])
        self.assertEqual(subtract((0, 10), [(1, 8), (2, 4)]), [(0, 1), (8, 10)])


if __name__ == '__main__':
    unittest.main()
