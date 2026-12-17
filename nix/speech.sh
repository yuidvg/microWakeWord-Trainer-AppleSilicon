# Body of the mww-speech program. nix/tts-corpus.nix prepends:
#   pieces  the derivation (.drv) of every piece, in the order they are joined
#   corpus  the derivation of the joined corpus

usage() {
  cat <<'USAGE'
Usage: mww-speech --roots DIR

Generates the speech corpus one piece at a time and prints its /nix/store
path.

  --roots DIR  Receives a link to every finished piece and to the corpus,
               each named after what it points to, and the link "corpus" to
               the corpus built last. Nix's garbage collector keeps what a
               link points to, so the finished pieces of an interrupted run
               survive a collection. Delete the folder when the corpus is no
               longer needed.

A piece that is already in /nix/store is not generated again: after a crash
or a reboot the same command continues with the first missing piece.
USAGE
}

roots=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --roots)
      # A missing or empty word is what an unset variable leaves behind in a
      # command. Without this, bash ends the program with its own "unbound
      # variable" for the first, and the second is reported as no --roots.
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "--roots needs a folder, and none was given. Name the one that receives the links: --roots DIR" >&2
        exit 2
      fi
      if [[ "$2" == --* ]]; then
        echo "--roots needs a folder, and the next word is the option $2. (For a folder whose name starts with --, write ./$2.)" >&2
        exit 2
      fi
      if [[ -n "$roots" ]]; then
        echo "--roots was given twice. It takes one folder." >&2
        exit 2
      fi
      roots="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
if [[ -z "$roots" ]]; then
  echo "--roots is required." >&2
  exit 2
fi
# mkdir and cd read some names as something else than the folder of that
# name: one that starts with a dash is an option, "-" is for cd the folder the
# shell was in before, and where a shell exports CDPATH, cd looks there first
# for a relative name, enters a folder of that name somewhere else and prints
# where it went. A name that starts with "./" is read as it is written.
if [[ "$roots" != /* ]]; then
  roots="./$roots"
fi
mkdir -p -- "$roots"
resolved="$(CDPATH="" cd -- "$roots" >/dev/null && env pwd -P)"
# A line break at the end of a name is lost when the answer is read, and what
# is left names another folder.
if [[ ! "$resolved" -ef "$roots" ]]; then
  echo "The folder ${roots#./} cannot be used: its name is not read back as it is written (a line break at its end?)." >&2
  exit 1
fi
roots="$resolved"

# Links are named after the derivation, hash included, so two corpora can
# share one folder and each keeps its own pieces and its own joined corpus.
# "corpus" is a second link, to the corpus link of this run: a fixed name to
# read the path from. It protects nothing itself; the link it leads to does.
corpus_name="$(basename "$corpus" .drv)"

# Nix writes the other links, and replaces nothing but a link into its store.
# "corpus" is written here with ln, which takes whatever has that name: it
# puts the link inside a folder, and it replaces a file. So the name must be
# free or hold a link. Checked before the hours of generation, and again when
# the link is written, for what appeared in between.
refuse_corpus_that_is_not_a_link() {
  if [[ -e "$roots/corpus" && ! -L "$roots/corpus" ]]; then
    echo "$roots/corpus exists and is not a link. mww-speech writes its link \"corpus\" under that name. Move it away and run the same command again, or name another folder with --roots." >&2
    exit 2
  fi
}
refuse_corpus_that_is_not_a_link

declare -A current=([corpus]=1 [$corpus_name]=1)
number=0
for piece in "${pieces[@]}"; do
  name="$(basename "$piece" .drv)"
  current[$name]=1
  number=$((number + 1))
  echo "── piece $number of ${#pieces[@]}: ${name#*-}" >&2
  nix build "$piece^out" --out-link "$roots/$name" -L
done
nix build "$corpus^out" --out-link "$roots/$corpus_name" -L
refuse_corpus_that_is_not_a_link
ln -sfn "$corpus_name" "$roots/corpus"

other=0
for link in "$roots"/*; do
  if [[ -L "$link" && -z "${current[$(basename "$link")]:-}" ]]; then
    other=$((other + 1))
  fi
done
if [[ "$other" -gt 0 ]]; then
  echo "Note: $other link(s) in $roots are not part of this corpus (another corpus, or this" >&2
  echo "one before its settings changed). Delete them when those pieces are no longer needed." >&2
fi

readlink "$roots/$corpus_name"
