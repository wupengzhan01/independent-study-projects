"""Provide reachability masks for the two observation categories."""
from mymap import MyMap

class RouteAdapter(MyMap):
    def __init__(self, reachable):
        super().__init__(reachable)
        self.primary_roadmap = self.reachable.copy()
        self.secondary_roadmap = self.reachable.copy()

    def get_navigation_matrix(self, matrix_type="primary", exclude_visited=True):
        return super().get_navigation_matrix(exclude_visited=exclude_visited)

    def get_coordinates(self, row, column):
        return int(column), int(row)
