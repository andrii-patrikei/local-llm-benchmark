Established findings (Dec 21; dev = these 54 children, locked = the 27 kept apart):
- The map was fine, its reading was not. K-medoids on the 25 prototypes treats a node with
  1 segment like a node with 40. With the same robust map, reading the groups from the
  links between nodes (robust_links) gives 4 to 5 points more, also on the locked children.
- Letting ten short maps vote (vote_links) gives 6 to 7 points more than robust_map.
- With the article's reading a map is no better than plain k-means on the same features.
- Spectral clustering without any map (spectral_7) is as good as vote_links on the locked
  children: the map is not needed for the accuracy, only for the picture.
- Bigger is not better: read through links, 7x7 and 8x8 are best; 10x10 loses 3 points and
  12x12 loses 11, because 384 training segments leave too few links per node.
