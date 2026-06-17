import networkx as nx
import folium
from pyproj import Geod

geodesic = Geod(ellps="WGS84")


class BetterGraph(nx.DiGraph):
    """
    graph class based on networkx.graph with additional plotting capability with the method 'create_interactive_graph_plot'
    """

    def __init__(self):
        super().__init__()

    def create_interactive_graph_plot(
        self, storage_path=None, center_position=[50.65786924405231, 10.247571509549266]
    ):
        # Create position dictionary
        # pos_dict = self.return_pos_dict()

        # Create folium map
        folium_map = folium.Map(location=center_position)
        geodesic = Geod(ellps="WGS84")

        # Add nodes to map
        for node in self.nodes(data=True):
            folium.Marker(
                folium.utilities._locations_mirror(
                    tuple([node[1]["long"], node[1]["lat"]])
                ),
                popup=node[0],
            ).add_to(folium_map)

        # Add edges to the map
        for index, edge in enumerate(self.edges()):
            v = self.nodes[edge[0]]
            u = self.nodes[edge[1]]

            # get middle position on edge between u and v
            middle_pos = geodesic.npts(u["long"], u["lat"], v["long"], v["lat"], 1)[0]
            folium.PolyLine(
                [folium.utilities._locations_mirror(tuple([u["long"], u["lat"]]))]
                + [tuple(folium.utilities._locations_mirror(middle_pos))]
                + [folium.utilities._locations_mirror(tuple([v["long"], v["lat"]]))]
            ).add_to(folium_map)
            # Add arrow
            # get rotations from forward azimuth of the line pieces and add an offset of 90°
            rotation = geodesic.inv(u["long"], u["lat"], v["long"], v["lat"])[0] + 90
            print(edge[0])
            # create the arrow
            end_pos = folium.utilities._locations_mirror(tuple([v["long"], v["lat"]]))
            folium.RegularPolygonMarker(
                location=list(folium.utilities._locations_mirror(middle_pos)),
                color="red",
                fill=True,
                fill_color="red",
                fill_opacity=1,
                number_of_sides=3,
                rotation=rotation,
                popup=index,
            ).add_to(folium_map)

        # Save Map to filepath if desired
        if storage_path is not None:
            folium_map.save(storage_path)
        else:
            return folium_map


def calculate_line_point_coordinates_of_edges(
    graph, N, include_destination_points=False
):
    """
    Calculates the line points along all edges of the graph given the the 'graph' argument. 'N' specifies the
    number of middle points, meaning that the edge will be divided in N segments and N points will be returned
    as the edge origin is included but not the destination point.
    """
    line_point_list = []

    for edge in graph.edges:
        # get origin node and destination node:
        origin_node = edge[0]
        destination_node = edge[1]
        # get geo coordinates for these nodes:
        try:
            origin_lat = float(graph.nodes[origin_node]["lat"])
            origin_long = float(graph.nodes[origin_node]["long"])
            destination_lat = float(graph.nodes[destination_node]["lat"])
            destination_long = float(graph.nodes[destination_node]["long"])
        except KeyError as e:
            raise KeyError(
                f"Node attributes must include 'lat' and 'long'. Missing {e.args[0]} on node."
            )

        # Calculate N equally spaced positinons of points between origin node position and destination node position (excluding start and end)
        if N > 1:
            line_points = geodesic.npts(
                lon1=origin_long,
                lat1=origin_lat,
                lon2=destination_long,
                lat2=destination_lat,
                npts=N - 1,
            )
            if include_destination_points:
                line_point_list.append(
                    [(origin_long, origin_lat)]
                    + line_points
                    + [(destination_long, destination_lat)]
                )
            else:
                line_point_list.append([(origin_long, origin_lat)] + line_points)
        else:
            line_points = []
            if include_destination_points:
                line_point_list.append(
                    [(origin_long, origin_lat)]
                    + line_points
                    + [(destination_long, destination_lat)]
                )
            else:
                line_point_list.append([(origin_long, origin_lat)] + line_points)
    return line_point_list
