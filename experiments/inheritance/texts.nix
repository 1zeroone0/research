# Written for this experiment, so Inkling can't have seen them.
{
  first = ''
    Rain had been falling on the orchard since noon, and the ladders leaned against the trees like tired men. Tomas picked the last of the low branches by feel, dropping the pears into the basket without looking. His sister called from the barn that the truck would not start again. He laughed, because it never started when the road was wet, and because there was nothing in the baskets that would spoil before morning. They would push it down the hill at first light, as their father had done, and it would cough and catch at the bend by the mill.
  '';
  harbor = ''
    The ferry left the harbor a little after six, when the fog had thinned enough to show the second buoy. Marta stood at the rail with her coat buttoned to the neck and counted the gulls. There were eleven, then nine, then none, as if the birds had decided together that nothing on the boat was worth the effort. Behind her the engine changed its note. The captain had told them the crossing would take forty minutes, and that the tide would do half the work if they let it. She thought about the letter in her bag, which she had read so often that the folds had begun to tear, and about the brother who had written it. He would be waiting on the other side, or he would not. Either way she had already decided what to say first.
  '';
  queue = ''
    def drain(queue, limit):
        """Take up to limit items from the queue and return them in order."""
        taken = []
        while queue and len(taken) < limit:
            item = queue.pop(0)
            if item is None:
                continue
            taken.append(item)
        return taken
    
    
    def total(items, key):
        result = 0
        for item in items:
            result += item.get(key, 0)
        return result
    
    
    if __name__ == "__main__":
        queue = [{"size": 3}, None, {"size": 5}, {"size": 8}]
        first = drain(queue, 2)
        print(total(first, "size"))
        print(len(queue))
  '';
  keys = ''
    The red key opens the blue box. The blue box holds the green key. The green key opens the white box. The white box holds the black key. The black key opens the yellow box. The yellow box holds the silver key. The silver key opens the brown box. The brown box holds a coin. Which box does the green key open? The green key opens the white box. What does the white box hold? The white box holds the black key. Which box does the black key open? The black key opens the yellow box. What does the yellow box hold? The yellow box holds the silver key. What does the brown box hold? The brown box holds a coin.
  '';
  sums = ''
    14 + 25 = 39. 31 + 46 = 77. 52 + 17 = 69. 63 + 28 = 91. 45 + 38 = 83. 27 + 56 = 83. 19 + 64 = 83. 72 + 19 = 91. 36 + 47 = 83. 58 + 25 = 83. 81 + 12 = 93. 29 + 33 = 62. 44 + 37 = 81. 66 + 15 = 81. 23 + 59 = 82. 75 + 16 = 91. 38 + 24 = 62. 57 + 34 = 91.
  '';
}
