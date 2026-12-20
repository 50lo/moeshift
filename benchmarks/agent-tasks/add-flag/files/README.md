# count.py

Count lines, words and characters in text files.

```sh
python3 count.py notes.txt
python3 count.py notes.txt other.txt
```

With more than one file the last row is a total. A file that cannot be read
is reported on stderr and the exit status is 1.
