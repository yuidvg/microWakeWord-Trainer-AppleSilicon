# Body of the mww-train program. nix/train-program.nix prepends:
#   private_stages   /nix/store path of private-stages.nix
#
# The program is the same for every training. What one training hands to the
# stages (phrase, tools, corpora, feature sets: nothing confidential) is a
# file of name=value lines, and the mww-train that nix/training.nix builds for
# a training passes it as --stage-arguments. Those values are therefore never
# part of this text: the program can be built and checked before any corpus
# or feature set exists, and no value can break it.

usage() {
  cat <<'USAGE'
Usage: mww-train --private-store DIR --out DIR [options]

Trains the wake word and copies the model files into --out.

  --private-store DIR  Nix store for everything derived from your recordings:
                       trimmed copies, features, checkpoints, build logs.
                       Created with, or set to, mode 700. It is never
                       written to /nix/store.
  --out DIR            Receives <word>.tflite, <word>.esphome.json and
                       <word>.wake-bundle.json, and <word>.boundary.tflite
                       with --with-boundary.
  --personal DIR       Recordings of the wake word (*.wav). Read in place.
  --negative DIR       Recordings that must not wake (*.wav). Read in place.
  --with-boundary      Also train the wake-end boundary model.
  --dry-run            Build nothing; --out is not needed. With --private-store,
                       list the stages that are not built yet there, and what
                       a training would first clear away after a run that was
                       interrupted. The store is created and the recordings
                       are copied into it for that, as at the start of a
                       training. Without --private-store, check that the
                       training can be assembled: every stage is evaluated in
                       a store that is thrown away, and the recordings are not
                       read or copied. With --delete-private-store, say what
                       would be deleted and delete nothing.
  --delete-private-store
                       Delete the store in --private-store, then exit. Other
                       files in that folder are kept.

Keep the recordings and the private store away from every flake.nix: not in
the folder of one, and not among the files Git tracks in a repository that
holds one, wherever in the repository the flake.nix lies. When a flake is
evaluated, Nix copies its folder into /nix/store, or everything Git tracks of
its repository. mww-train stops when it sees that this would happen to them.

A stage is rebuilt only when its inputs changed, so adding one recording
reruns that feature set and the training, not the generated-speech features.
USAGE
}

private_store=""
out_dir=""
personal_dir=""
negative_dir=""
attribute="package"
delete_private_store=0
dry_run=0
stage_arguments_file=""
given=" "
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage-arguments|--private-store|--out|--personal|--negative)
      # A value that is missing or empty is what an unset variable leaves
      # behind in a script. Going on would train without the recordings
      # somebody meant to pass, and say nothing.
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "$1 needs a value, and none was given." >&2
        exit 2
      fi
      if [[ "$2" == --* ]]; then
        echo "$1 needs a value, and the next word is the option $2. (For a folder whose name starts with --, write ./$2.)" >&2
        exit 2
      fi
      if [[ "$given" == *" $1 "* ]]; then
        case "$1" in
          --personal|--negative)
            echo "$1 was given twice. It takes one folder: put all recordings of that kind into it." >&2
            ;;
          *) echo "$1 was given twice." >&2 ;;
        esac
        exit 2
      fi
      given+="$1 "
      case "$1" in
        --stage-arguments) stage_arguments_file="$2" ;;
        --private-store) private_store="$2" ;;
        --out) out_dir="$2" ;;
        --personal) personal_dir="$2" ;;
        --negative) negative_dir="$2" ;;
      esac
      shift 2
      ;;
    --with-boundary) attribute="packageWithBoundary"; shift ;;
    --dry-run) dry_run=1; shift ;;
    --delete-private-store) delete_private_store=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$private_store" ]] && [[ "$dry_run" == "0" || "$delete_private_store" == "1" ]]; then
  echo "--private-store is required." >&2
  exit 2
fi

# "private/", "private/." and "private" name the same folder, but only the
# last can be asked whether it is a link.
while :; do
  case "$private_store" in
    ?*/.) private_store="${private_store%/.}" ;;
    ?*/) private_store="${private_store%/}" ;;
    *) break ;;
  esac
done

# Nix refuses a store below a symlink, and the recordings are passed to the
# evaluator as absolute paths, so folders are resolved before they are used.
#
# The store's folder is part of every stage's identity, so one folder must
# always resolve to one spelling. On a Mac a name can be typed in another
# letter case or Unicode form than it is stored in; the shell's own pwd keeps
# what was typed, the program `pwd` answers with the stored name.
#
# cd reads some names as something else than the folder of that name: "-" is
# the folder the shell was in before, a name that starts with a dash is an
# option, and CDPATH sends a relative name to another folder and makes cd
# print it. A name that starts with "./" is read as it is written. A line
# break at the end of a name is lost when the answer is read, which would name
# another folder, so the answer is compared with what was asked.
resolve_dir() {
  local named="$1" resolved
  if [[ "$named" != /* ]]; then
    named="./$named"
  fi
  resolved="$(CDPATH="" cd -- "$named" >/dev/null && env pwd -P)" || return 1
  if [[ ! "$resolved" -ef "$named" ]]; then
    echo "The folder $1 cannot be used: its name is not read back as it is written (a line break at its end?)." >&2
    return 1
  fi
  printf '%s\n' "$resolved"
}

# listed NAME...: the names, separated by commas.
listed() {
  local text="" name
  for name in "$@"; do
    text+="${text:+, }$name"
  done
  printf '%s' "$text"
}

# listed_ids ID...: the ids with commas between them, as lsof takes a list.
listed_ids() {
  local IFS=,
  printf '%s' "$*"
}

# What a tool has answered is read inside this shell, and not from a
# here-string (<<<) or a process substitution (< <(...)). An answer that has
# come must not be lost on its way to the command that reads it: bash writes a
# here-string of 64 KB or more to a temporary file, and opens a process
# substitution under /dev/fd, and where it cannot (a full volume, a sandbox)
# that command does not run, as if the answer had been empty.
#
# lines_of TEXT: the lines of the text in $lines, without the empty ones. The
# text is split at line breaks and at nothing else, and no name in it is
# taken for a pattern (noglob); both settings end with the function.
lines=()
lines_of() {
  local IFS=$'\n'
  local -
  set -o noglob
  # shellcheck disable=SC2206
  lines=($1)
}

# owner_is_let_in FOLDER: true when the folder is the user's own and its mode
# lets its owner in. A folder like that which still cannot be entered is
# closed by something else than its mode, an access list entry for one, and
# chmod does not open it.
owner_is_let_in() {
  local found owner mode
  found="$(/usr/bin/stat -L -f '%u %Lp' -- "$1" 2>/dev/null || true)"
  owner="${found%% *}"
  mode="${found#* }"
  [[ "$owner" == "$EUID" && "$mode" =~ ^[0-7]+$ ]] && (( 8#$mode & 8#100 ))
}

# others DIR: what the folder holds besides the store, one name per line.
# Only called as $(others DIR), so the shell options end with it.
others() {
  local entry
  shopt -s nullglob dotglob
  for entry in "$1"/*; do
    case "${entry##*/}" in
      store|state|log|.mww-train-deleting) ;;
      *) printf '  %s\n' "${entry##*/}" ;;
    esac
  done
}

# Which processes run on this Mac is asked of pgrep and lsof, and not of ps:
# macOS does not start /bin/ps inside a sandbox (sandbox-exec). An answer that
# does not come must not read as "no such process", or a build that is running
# would be taken for one that was interrupted. So both are first asked for
# something that is always there, the system's first process and this program,
# and the program stops when they do not answer.
#
# A sandbox can also show a program itself and what runs in the same sandbox,
# and nothing else. So lsof is asked about processes that this program did
# not start as well: those of this user that the system's first process is
# above (pgrep leaves out the ones above this program). Outside a sandbox it
# answers for every one of them that has not ended meanwhile, so pgrep is
# asked once more which of them still run. More of them have to answer than
# run and give no answer: one or two may have been started in the same
# sandbox, and something else than a sandbox may keep lsof from a few.
#
# Two cases look to this question as they do outside a sandbox, and the
# program goes on in them: the user has no such process, as in a build, or
# has none but ones of the same sandbox.
#
# After that first test every question is put by `ask`, which keeps what the
# tool said in $answer, the lines of it in $answer_lines, and the status the
# tool ended with in $answer_status. pgrep and lsof end with 0 or 1 when they
# have answered: 1 says that nothing matched, and from lsof also that it
# found not all it was asked for. Any other status is no answer: the tool
# could not be started (126 or 127), a signal stopped it (above 128), or it
# says itself that it failed (pgrep ends with 2 or 3 then). The program
# stops over that as well, and names the status. The lines are split by
# lines_of: lsof's list of every working directory is longer than 64 KB on a
# Mac that runs many processes.
#
# lsof has no status of its own for a failure: it ends with 1 then too, and
# has written nothing, as where nothing matched. So after the first test a
# question that names processes by their ids names this program with them,
# and the list of every working directory holds this program anyway: it runs
# and has a working directory, and an answer that does not show it is none
# (`ask_with_own`). Only the question for a folder (+D) cannot be put like
# that; stage_left_in says what stands in there. In the first test itself an
# lsof that fails answers for no process, and the program stops over that.
processes_seen=0
cannot_see_processes() {
  echo "mww-train cannot see which processes run on this Mac: pgrep or lsof gave no answer (a sandbox that keeps them back?)." >&2
  echo "It cannot tell a build that is running from one that was interrupted, so it stops here and has removed nothing." >&2
  exit 1
}
# ask TOOL COMMAND...: what the command prints, in $answer, its lines in
# $answer_lines, without the empty ones, and its status in $answer_status.
answer=""
answer_lines=()
answer_status=0
# The processes that stop_stage_left_in has sent a signal and not reported on
# yet. A question that gets no answer ends the program before that report.
signalled=""
# no_answer TOOL HOW-IT-ENDED: says that the tool gave no answer, and ends
# the program.
no_answer() {
  echo "mww-train asked $1 which processes run on this Mac and got no answer: $1 $2." >&2
  echo "It cannot tell a build that is running from one that was interrupted, so it stops here, and stops or removes nothing more." >&2
  if [[ -n "$signalled" ]]; then
    echo "Before that it had sent these a signal to end, and cannot say whether they have ended: process $signalled." >&2
  fi
  exit 1
}
ask() {
  local tool="$1"
  shift
  answer_status=0
  answer="$("$@" 2>/dev/null)" || answer_status=$?
  if [[ "$answer_status" -gt 1 ]]; then
    no_answer "$tool" "ended with status $answer_status (a sandbox that keeps it back?)"
  fi
  lines_of "$answer"
  answer_lines=("${lines[@]}")
}
# ask_with_own COMMAND...: `ask lsof`, for a question whose answer holds this
# program. One that does not is no answer, whatever status lsof ended with:
# with 1 it has failed by itself, and with 0 it says that nothing went wrong,
# which the answer then belies.
ask_with_own() {
  local line how
  ask lsof "$@"
  for line in "${answer_lines[@]}"; do
    if [[ "$line" == "p$$" ]]; then
      return 0
    fi
  done
  how="ended with status $answer_status and did not show mww-train itself, which runs"
  if [[ "$answer_status" == "1" ]]; then
    how+=" (lsof ends with 1 where it fails by itself, as where nothing matched)"
  fi
  no_answer lsof "$how"
}
see_processes() {
  local first own line process hidden=0
  local -a apart=()
  local -A questioned=() replied=()
  if [[ "$processes_seen" == "1" ]]; then
    return 0
  fi
  first="$(/usr/bin/pgrep -a -P 0 2>/dev/null || true)"
  own="$(/usr/sbin/lsof -a -p "$$" -d cwd -Fp 2>/dev/null || true)"
  if [[ $'\n'"$first"$'\n' != *$'\n'1$'\n'* || "${own%%$'\n'*}" != "p$$" ]]; then
    cannot_see_processes
  fi
  ask pgrep /usr/bin/pgrep -u "$EUID" -P 1
  apart=("${answer_lines[@]}")
  if [[ ${#apart[@]} -gt 0 ]]; then
    for process in "${apart[@]}"; do
      questioned[$process]=1
    done
    ask lsof /usr/sbin/lsof -a -p "$(listed_ids "${apart[@]}")" -d cwd -Fp
    for line in "${answer_lines[@]}"; do
      if [[ "$line" == p* && -n "${questioned[${line#p}]:-}" ]]; then
        replied[${line#p}]=1
      fi
    done
    if [[ ${#replied[@]} -lt ${#apart[@]} ]]; then
      ask pgrep /usr/bin/pgrep -u "$EUID" -P 1
      for process in "${answer_lines[@]}"; do
        if [[ -n "${questioned[$process]:-}" && -z "${replied[$process]:-}" ]]; then
          hidden=$((hidden + 1))
        fi
      done
    fi
    if [[ ${#replied[@]} -le $hidden ]]; then
      cannot_see_processes
    fi
  fi
  processes_seen=1
}

# nix_process ID: true when that process is running and is a Nix. pgrep leaves
# out its own callers unless it is told not to (-a).
nix_process() {
  local process
  see_processes
  ask pgrep /usr/bin/pgrep -a -x nix
  for process in "${answer_lines[@]}"; do
    if [[ "$process" == "$1" ]]; then
      return 0
    fi
  done
  return 1
}

# Nix stops a stage when it is interrupted itself. A Nix that is killed
# outright (kill -9, or the system ran out of memory) stops nothing. Its
# stage's log leads nowhere from then on: a training ends over that at its
# next line of log, but a stage that stays quiet goes on. It writes into its
# output, where the next build of the same stage writes too, and into a store
# that was deleted meanwhile.
#
# stage_left_in FOLDER: the processes of such a stage in the working folder a
# Nix left behind, in $stage_processes, and with the names of their programs
# in $stage_named. Three things are asked of a process:
#   where it works    A stage keeps its working directory in that folder or
#                     below it. lsof is asked for the folder itself (+D), not
#                     for its name: it prints names in a spelling of its own
#                     (a character outside ASCII where no UTF-8 locale is
#                     set, and a backslash, a tab or a line break everywhere).
#   no terminal       Nix gives a stage none (pgrep -t -). A shell that was
#                     left standing in the folder has one. pgrep leaves out
#                     the processes above this program, and rightly: what
#                     started this program is nothing a Nix left behind.
#   nothing above     The Nix that started the stage is gone, and the system
#                     (process 1) has taken its place. A process that a
#                     running program started belongs to that program, also
#                     when it works in the folder: a script that saves what
#                     the stage had written. So a process counts when the one
#                     above it is process 1, or counts itself.
#
# These do not tell a stage from every other process. A job that a script
# started in the folder and left in the background when it ended has all
# three and is stopped as the stage; a dry run names it first. And a process
# that works in the folder while the first process of its stage works
# somewhere else is not stopped: nothing that counts is above it. It is named
# in $stage_others, with every other process without a terminal that works in
# the folder and does not count. What pgrep did not list at all has a
# terminal, or is above this program, or has ended since the folder was gone
# through. So it is asked about once more, by its id, and what still runs is
# named in $stage_terminal. So the user is told of everything that goes on
# working where the folder was.
#
# From the folder, lsof does not reach every working directory: not one that
# was removed under its process, and not one below a folder that cannot be
# read. It still prints the name such a directory had. So lsof is asked for
# the names as well, and a process that works under the folder's name, and
# that the folder did not lead to, is asked about once more by its id. One
# without a terminal that still works there is put into $stage_unreached. A
# name is no ground for a signal (see "where it works"): the caller stops
# over such a process and names it. One that pgrep did not list is no ground
# to stop over, there as in the folder itself, and is named in
# $stage_terminal with the others of its kind. For the names lsof is
# given a UTF-8 locale, whatever the caller's is, so that it writes a
# character outside ASCII as it is. A folder whose name it spells in its own
# way all the same (a backslash, a tab, a line break, or another character
# that is not printed) is not found like this. No stage of this repository
# removes or closes the folder it works in.
#
# The names stand in as well where lsof fails at the question for the folder
# and ends as if nothing matched (see `ask_with_own`): that question cannot
# hold this program. The processes of a stage are missing from its answer
# then, like ones that the folder does not lead to, and the caller stops over
# them in the same words.
stage_processes=()
declare -A stage_program=()
stage_named=""
stage_others=""
stage_terminal=""
stage_unreached=""
stage_left_in() {
  local folder="$1" line process="" parent found=1
  local -a standing=() by_name=() apart=() unlisted=()
  local -A above=() programs=() candidate=() counted=() without_terminal=() runs=()
  stage_processes=()
  stage_program=()
  stage_named=""
  stage_others=""
  stage_terminal=""
  stage_unreached=""
  see_processes
  # Per process: p its id, c its program, n the name of its working directory.
  ask_with_own env LC_ALL=en_US.UTF-8 /usr/sbin/lsof -a -d cwd -Fpcn
  for line in "${answer_lines[@]}"; do
    case "$line" in
      p*) process="${line#p}" ;;
      c*) programs[$process]="${line#c}" ;;
      n"$folder"|n"$folder"/*) by_name+=("$process") ;;
    esac
  done
  # Per process: p its id, R the id of the one above it, c its program.
  process=""
  ask lsof /usr/sbin/lsof -a -d cwd -FpRc +D "$folder"
  for line in "${answer_lines[@]}"; do
    case "$line" in
      p*) process="${line#p}"; standing+=("$process") ;;
      R*) above[$process]="${line#R}" ;;
      c*) programs[$process]="${line#c}" ;;
    esac
  done
  if [[ ${#standing[@]} -eq 0 && ${#by_name[@]} -eq 0 ]]; then
    return 0
  fi
  ask pgrep /usr/bin/pgrep -t -
  for process in "${answer_lines[@]}"; do
    without_terminal[$process]=1
    if [[ -n "${above[$process]:-}" ]]; then
      candidate[$process]=1
    fi
  done
  for process in "${by_name[@]}"; do
    if [[ -z "${above[$process]:-}" ]]; then
      apart+=("$process")
    fi
  done
  if [[ ${#apart[@]} -gt 0 ]]; then
    # Asked once more: a process that ended, or left the folder, while the
    # folder was gone through is missing there for that reason alone.
    process=""
    ask_with_own env LC_ALL=en_US.UTF-8 /usr/sbin/lsof -a -p "$(listed_ids "${apart[@]}" "$$")" -d cwd -Fpn
    for line in "${answer_lines[@]}"; do
      case "$line" in
        p*) process="${line#p}" ;;
        n"$folder"|n"$folder"/*)
          if [[ -n "${without_terminal[$process]:-}" ]]; then
            stage_unreached+="${stage_unreached:+, }$process ${programs[$process]:-}"
          else
            stage_terminal+="${stage_terminal:+, }$process ${programs[$process]:-}"
          fi
          ;;
      esac
    done
  fi
  # lsof lists a process before or after the one above it, so the list is
  # gone through until nothing more is found.
  while [[ "$found" == "1" ]]; do
    found=0
    for process in "${standing[@]}"; do
      if [[ -z "${candidate[$process]:-}" || -n "${counted[$process]:-}" ]]; then
        continue
      fi
      parent="${above[$process]}"
      if [[ "$parent" == "1" || -n "${counted[$parent]:-}" ]]; then
        counted[$process]=1
        found=1
      fi
    done
  done
  for process in "${standing[@]}"; do
    if [[ -n "${counted[$process]:-}" ]]; then
      stage_processes+=("$process")
      stage_program[$process]="${programs[$process]:-}"
      stage_named+="${stage_named:+, }$process ${programs[$process]:-}"
    elif [[ -n "${candidate[$process]:-}" ]]; then
      stage_others+="${stage_others:+, }$process ${programs[$process]:-}"
    else
      unlisted+=("$process")
    fi
  done
  if [[ ${#unlisted[@]} -gt 0 ]]; then
    running_of "${unlisted[@]}"
    for process in "${running_now[@]}"; do
      runs[$process]=1
    done
    for process in "${unlisted[@]}"; do
      if [[ -n "${runs[$process]:-}" ]]; then
        stage_terminal+="${stage_terminal:+, }$process ${programs[$process]:-}"
      fi
    done
  fi
}

# run_from_inside FOLDER: true when this command is run in that folder or
# below it. The folder would be removed under this program, and the Nix it
# starts next does not run in a folder that is gone ("cannot get cwd").
run_from_inside() {
  local here
  here="$(env pwd -P)"
  [[ "$here" == "$1" || "$here" == "$1"/* ]]
}

# running_of ID...: of these processes, the ones that run now, in
# $running_now. One that has ended and only waits for its parent to ask how is
# not among them: lsof lists it no more than one that is gone. Nothing that
# was not asked about is put there, whatever lsof prints: not this program
# either, which lsof is asked about along with them (see `ask_with_own`).
running_now=()
running_of() {
  local line process
  local -A asked_about=()
  running_now=()
  for process in "$@"; do
    asked_about[$process]=1
  done
  ask_with_own /usr/sbin/lsof -a -p "$(listed_ids "$@" "$$")" -d cwd -Fp
  for line in "${answer_lines[@]}"; do
    if [[ "$line" == p* && -n "${asked_about[${line#p}]:-}" ]]; then
      running_now+=("${line#p}")
    fi
  done
}

# still_running ID...: true while one of these processes runs.
still_running() {
  running_of "$@"
  [[ ${#running_now[@]} -gt 0 ]]
}

# stop_stage_left_in FOLDER: stop those processes, and look again until none
# is left: a stage can start another process while it is being stopped.
# Returns 1, and says why, when the folder is still worked in afterwards, or
# when a process that was asked to end still runs.
#
# A process is asked to end, and gets the harder signal when it has not ended
# five seconds later, wherever it works by then: asked to end, a process can
# go to another folder, or take its own away, and run on, and it would write
# into the stage's output beside the next build. The harder signal goes to no
# other process. The id of a process that has ended passes to another one in
# time, so a process is looked at every half second, and its id is dropped at
# the first look that does not show it running.
#
# What was sent a signal is kept in $signalled until this function reports on
# it: a question that gets no answer ends the program in `no_answer`, which
# then names these processes, so that none is left stopped or running unsaid.
stop_stage_left_in() {
  local folder="$1" look process stopped="" running="" unstopped="" refused=0
  local -a asked=() remaining=() every=()
  local -A shown=() surely=()
  if run_from_inside "$folder"; then
    echo "This command is run from inside $folder, the working folder an interrupted stage left behind. Run it from another folder." >&2
    return 1
  fi
  for look in 1 2 3 4 5 last; do
    stage_left_in "$folder"
    if [[ ${#stage_processes[@]} -eq 0 ]]; then
      # The folder leads to no stage any more. Only a process that is gone is
      # called stopped: each that was asked is asked about by its id.
      for process in "${every[@]}"; do
        if still_running "$process"; then
          running+="${running:+, }${shown[$process]}"
        else
          stopped+="${stopped:+, }${shown[$process]}"
        fi
      done
      # Each of them is named in what follows.
      signalled=""
      if [[ -n "$stopped" ]]; then
        echo "Stopped the stage that an interrupted run had left running (process $stopped)."
      fi
      if [[ -n "$running" ]]; then
        echo "Asked to end and still running: process $running. mww-train sends the harder signal only to a process that it saw running at every look since it asked. This one it did not, so it has not stopped it, and has left $folder as it is. The process may still write into the stage's output. Stop it, then run the same command again: a process that has left the folder is not found from there a second time." >&2
        refused=1
      fi
      if [[ -n "$stage_unreached" ]]; then
        echo "A process works in a folder that was in $folder and has been removed, or that cannot be read: process $stage_unreached. mww-train stops only what it finds from the folder itself, so it has not stopped this process and has left the folder as it is. Stop the process, then run the same command again." >&2
        refused=1
      fi
      if [[ "$refused" == "1" ]]; then
        return 1
      fi
      if [[ -n "$stage_others" ]]; then
        echo "Not stopped, because the program that started it is still running: process $stage_others. It works in $folder too."
      fi
      if [[ -n "$stage_terminal" ]]; then
        echo "Not stopped, because it has a terminal or is what runs this command: process $stage_terminal. It works in $folder too."
      fi
      return 0
    fi
    if [[ "$look" == "last" ]]; then
      # The folder leads to these still, asked or not.
      for process in "${stage_processes[@]}"; do
        if [[ -z "${shown[$process]:-}" ]]; then
          every+=("$process")
          shown[$process]="$process ${stage_program[$process]:-}"
        fi
        surely[$process]=1
      done
      break
    fi
    asked=("${stage_processes[@]}")
    for process in "${asked[@]}"; do
      if [[ -z "${shown[$process]:-}" ]]; then
        every+=("$process")
      fi
      shown[$process]="$process ${stage_program[$process]:-}"
    done
    kill -TERM "${asked[@]}" 2>/dev/null || true
    signalled=""
    for process in "${every[@]}"; do
      signalled+="${signalled:+, }${shown[$process]}"
    done
    remaining=("${asked[@]}")
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      sleep 0.5
      running_of "${remaining[@]}"
      remaining=("${running_now[@]}")
      if [[ ${#remaining[@]} -eq 0 ]]; then
        break
      fi
    done
    if [[ ${#remaining[@]} -eq 0 ]]; then
      continue
    fi
    kill -KILL "${remaining[@]}" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      still_running "${remaining[@]}" || break
      sleep 0.5
    done
    running_of "${remaining[@]}"
    if [[ ${#running_now[@]} -gt 0 ]]; then
      # The harder signal has not ended these.
      for process in "${running_now[@]}"; do
        surely[$process]=1
      done
      break
    fi
  done
  # Named as not stopped: what the folder led to at the last look or the
  # harder signal has not ended, and then what was asked before and runs on
  # elsewhere. A process that has ended is not among them: it was sent a
  # signal, and is named as stopped.
  for process in "${every[@]}"; do
    if [[ -n "${surely[$process]:-}" ]]; then
      unstopped+="${unstopped:+, }${shown[$process]}"
    fi
  done
  for process in "${every[@]}"; do
    if [[ -z "${surely[$process]:-}" ]]; then
      if still_running "$process"; then
        unstopped+="${unstopped:+, }${shown[$process]}"
      else
        stopped+="${stopped:+, }${shown[$process]}"
      fi
    fi
  done
  # Each of them is named in what follows.
  signalled=""
  if [[ -n "$stopped" ]]; then
    echo "Stopped a part of the stage that an interrupted run had left running (process $stopped)."
  fi
  echo "The stage that an interrupted run left running could not be stopped (process $unstopped). Stop it, then run the same command again." >&2
  return 1
}

if [[ "$delete_private_store" == "1" ]]; then
  if [[ -L "$private_store" && ! -e "$private_store" ]]; then
    echo "$private_store is a link to a folder that is not there or cannot be reached (a volume that is not mounted? a folder that cannot be entered?). Nothing was deleted." >&2
    exit 1
  fi
  if [[ ! -d "$private_store" ]]; then
    # A name that leads through a folder that cannot be entered does not say
    # whether the store is there. So the part of the name that exists is
    # asked: where it is such a folder, the store may be below it, whole.
    # The walk ends at a link, too: one that leads nowhere, or into a folder
    # that cannot be entered, says as little about what is below it.
    existing="$private_store"
    while [[ ! -e "$existing" && ! -L "$existing" ]]; do
      case "$existing" in
        */*) existing="${existing%/*}"; existing="${existing:-/}" ;;
        *) existing="."; break ;;
      esac
    done
    if [[ -L "$existing" && ! -e "$existing" ]]; then
      echo "$private_store: $existing is a link to a folder that is not there or cannot be reached (a volume that is not mounted? a folder that cannot be entered?), so mww-train cannot tell whether a store is there. Nothing was deleted." >&2
      exit 1
    fi
    if [[ -d "$existing" && ! -x "$existing" ]]; then
      if owner_is_let_in "$existing"; then
        echo "$private_store: the folder $existing cannot be entered, although its mode allows it: something else keeps its owner out (an access list entry? ls -lde shows them). So mww-train cannot tell whether a store is there. Nothing was deleted." >&2
      else
        echo "$private_store: the folder $existing cannot be entered (its mode does not allow it), so mww-train cannot tell whether a store is there. Nothing was deleted." >&2
      fi
      exit 1
    fi
    echo "Nothing to delete: $private_store does not exist."
    exit 0
  fi
  if [[ ! -x "$private_store" ]]; then
    if owner_is_let_in "$private_store"; then
      echo "$private_store cannot be entered, although its mode allows it: something else keeps its owner out (an access list entry? ls -lde shows them). Nothing was deleted." >&2
    else
      echo "$private_store cannot be entered: its mode does not allow it. Nothing was deleted. Set its mode yourself (chmod 700), then run the same command again." >&2
    fi
    exit 1
  fi
  # The store may be reached through a link. Removing the link would leave
  # everything in place, so the folder it leads to is the one emptied.
  named="$private_store"
  private_store="$(resolve_dir "$private_store")"
  # A deletion that was interrupted leaves this file. With it the next call
  # goes on, although part of what makes the folder a store is gone already.
  deleting="$private_store/.mww-train-deleting"
  # The note is written as a file. Through a link, the writing would empty
  # the file that the link leads to.
  if [[ -L "$deleting" ]]; then
    echo "$deleting is a link, and this program keeps a note of its own under that name. Nothing was deleted; remove the link yourself." >&2
    exit 1
  fi
  if [[ ! -e "$deleting" ]] && [[ ! -d "$private_store/store" || ! -d "$private_store/state" ]]; then
    echo "$private_store does not look like a private store (no store/ and state/); not deleting." >&2
    exit 1
  fi
  parts=()
  for part in store state log; do
    # Removing a link would report a deletion and leave the files it leads to.
    if [[ -L "$private_store/$part" ]]; then
      echo "$private_store/$part is a link, and this program deletes folders only. Nothing was deleted; remove what the link leads to yourself." >&2
      exit 1
    fi
    if [[ -e "$private_store/$part" ]]; then
      parts+=("$part")
    fi
  done
  # Every Nix process that uses a store keeps a file named after itself in
  # state/temproots. A stage that is being built would go on writing into the
  # folder after it was emptied.
  for user in "$private_store"/state/temproots/*; do
    user="${user##*/}"
    if [[ "$user" =~ ^[0-9]+$ ]] && nix_process "$user"; then
      echo "A Nix process ($user) is using the store in $private_store: a training or a dry run is running there. Nothing was deleted; let it end, or stop it, first." >&2
      exit 1
    fi
  done
  if [[ "$dry_run" == "1" ]]; then
    echo "Dry run: nothing was deleted. Without --dry-run this deletes, in $private_store:"
    for part in "${parts[@]}"; do
      echo "  $part/"
    done
    kept="$(others "$private_store")"
    if [[ -n "$kept" ]]; then
      echo "and keeps the other files of that folder:"
      echo "$kept"
    fi
    for left in "$private_store"/state/builds/*; do
      [[ -d "$left" && ! -L "$left" ]] || continue
      if run_from_inside "$left"; then
        echo "Run from this folder, the deletion would stop: the command is run from inside $left, the working folder an interrupted stage left behind."
        continue
      fi
      stage_left_in "$left"
      if [[ ${#stage_processes[@]} -gt 0 ]]; then
        echo "It first stops the stage that an interrupted run left running (process $stage_named)."
      fi
      if [[ -n "$stage_unreached" ]]; then
        echo "The deletion would stop with an error at $left: process $stage_unreached works in a folder there that has been removed, or that cannot be read. Stop that process first."
        continue
      fi
      if [[ -n "$stage_others" ]]; then
        echo "It does not stop what a program that is still running started in $left (process $stage_others)."
      fi
      if [[ -n "$stage_terminal" ]]; then
        echo "It does not stop what has a terminal, or runs this command, in $left (process $stage_terminal)."
      fi
    done
    exit 0
  fi
  # A stage whose Nix was killed may still be running; see stage_left_in.
  for left in "$private_store"/state/builds/*; do
    [[ -d "$left" && ! -L "$left" ]] || continue
    stop_stage_left_in "$left" || exit 1
  done
  : > "$deleting"
  # Only what Nix keeps here goes; anything else in the folder is the user's.
  # Store paths are read-only, and a stage may have closed a folder of its
  # own, so everything is opened first.
  for part in "${parts[@]}"; do
    chmod -R u+rwX "${private_store:?}/$part"
    rm -rf "${private_store:?}/$part"
  done
  rm -f "$deleting"
  kept="$(others "$private_store")"
  if [[ -n "$kept" ]]; then
    echo "Deleted the store in $private_store. The folder holds other files, which were kept:"
    echo "$kept"
  elif [[ -L "$named" ]]; then
    echo "Deleted the store in $private_store."
  elif rmdir "$private_store" 2>/dev/null; then
    echo "Deleted $private_store"
  else
    echo "Deleted the store in $private_store. The empty folder could not be removed."
  fi
  if [[ -L "$named" ]]; then
    # A link that leads nowhere would stop the next training at this name.
    echo "$named is a link to that folder. The link and the folder were kept, so the same --private-store can be used again."
  fi
  exit 0
fi

if [[ "$dry_run" == "0" && -z "$out_dir" ]]; then
  echo "--out is required." >&2
  exit 2
fi
if [[ -z "$stage_arguments_file" ]]; then
  echo "--stage-arguments is missing. Run the mww-train that is built for one training (lib.mkTraining); this program by itself can only delete a private store." >&2
  exit 2
fi
# The model files are written when the training is over. A place that cannot
# take them stops the run now, not hours later.
if [[ -n "$out_dir" && -e "$out_dir" && ! -d "$out_dir" ]]; then
  echo "--out $out_dir is not a folder." >&2
  exit 2
fi

# The recordings are the WAV files directly inside the folder. A folder
# without any would train without recordings, and that must not happen without
# a word. For the same reason a recording that the stages would not get is
# refused here:
#   a link         Nix copies the link, not the audio. In the store it leads
#                  nowhere, or to a file that can change without the stages
#                  running again.
#   a second name  Two names that differ only in the case of their letters
#                  cannot both be kept on a Mac's volume; Nix renames one, and
#                  it is no longer a .wav.
require_recordings() {
  local option="$1" dir="$2" entry inner name lower
  local found=0
  local -a inside=() links=() clashes=()
  local -A spelled=()
  for entry in "$dir"/*; do
    name="${entry##*/}"
    if [[ -L "$entry" && "$name" == *.[Ww][Aa][Vv] ]]; then
      links+=("$name")
    elif [[ -d "$entry" ]]; then
      for inner in "$entry"/*.[Ww][Aa][Vv]; do
        if [[ -e "$inner" ]]; then
          inside+=("$name")
          break
        fi
      done
    elif [[ -f "$entry" && "$name" == *.[Ww][Aa][Vv] ]]; then
      found=1
      lower="${name,,}"
      if [[ -n "${spelled[$lower]:-}" ]]; then
        clashes+=("${spelled[$lower]} and $name")
      else
        spelled[$lower]="$name"
      fi
    fi
  done
  if [[ ${#links[@]} -gt 0 ]]; then
    echo "$option $dir: these are links, not recordings: $(listed "${links[@]}"). The stages are built from the files in the folder, and Nix would copy a link as a link." >&2
    echo "Put the recordings themselves into the folder (cp -L copies what a link leads to)." >&2
    exit 2
  fi
  if [[ ${#clashes[@]} -gt 0 ]]; then
    echo "$option $dir holds recordings whose names differ only in the case of their letters: $(listed "${clashes[@]}")." >&2
    echo "The store on this Mac cannot keep both names; rename one of each pair." >&2
    exit 2
  fi
  if [[ "$found" == "0" ]]; then
    echo "$option $dir holds no recording: no file directly inside it ends in .wav." >&2
    if [[ ${#inside[@]} -gt 0 ]]; then
      echo "Folders inside it are not read ($(listed "${inside[@]}")); move the recordings up." >&2
    fi
    exit 2
  fi
  if [[ ${#inside[@]} -gt 0 ]]; then
    echo "Note: $option reads the files directly inside $dir only. Not read: $(listed "${inside[@]}")" >&2
  fi
}

refuse_nix_volume() {
  case "$1" in
    /nix|/nix/*) echo "--private-store must be outside /nix." >&2; exit 2 ;;
  esac
}

# tracked WORK_TREE ARGUMENT...: `git ls-files` in the repository of that
# folder. It lists what Git tracks, which includes files that were added and
# not committed yet, named from the top of the repository. Settings in the
# caller's environment for another repository, or for how names are read, must
# not decide the answer. As the calls are written now, GIT_DIR, GIT_INDEX_FILE,
# GIT_COMMON_DIR, GIT_LITERAL_PATHSPECS, GIT_ICASE_PATHSPECS and
# GIT_CEILING_DIRECTORIES would; the others are taken out as a precaution.
tracked() {
  local work_tree="$1"
  shift
  env -u GIT_DIR -u GIT_WORK_TREE -u GIT_INDEX_FILE -u GIT_COMMON_DIR \
    -u GIT_LITERAL_PATHSPECS -u GIT_GLOB_PATHSPECS -u GIT_NOGLOB_PATHSPECS \
    -u GIT_ICASE_PATHSPECS -u GIT_CEILING_DIRECTORIES \
    GIT_DISCOVERY_ACROSS_FILESYSTEM=1 \
    git -c core.quotePath=false -C "$work_tree" ls-files --cached --full-name "$@"
}

# answered WORK_TREE ARGUMENT...: the same, with Git's answer in $answer.
# What Git says beside its answer (a warning, a trace) is not a file name, so
# only a Git that fails is quoted: $answer is then what it said, and the
# status is 1.
answer=""
answered() {
  if answer="$(tracked "$@" 2>/dev/null)"; then
    return 0
  fi
  answer="$(tracked "$@" 2>&1 >/dev/null || true)"
  return 1
}

# below TOP PATH: the name of PATH below the folder TOP, "" for TOP itself, in
# $below_name. Printed and read with $(...), a name would lose a line break
# at its end, and would be the name of another folder.
below_name=""
below() {
  below_name="${2#"$1"}"
  below_name="${below_name#/}"
}

# Nix copies a flake's folder into /nix/store whenever the flake is evaluated,
# and `nix build .#train` is enough for that. /nix/store can be read by every
# account of this Mac and is outside FileVault, so the recordings and the
# private store must not be where such a copy takes them. What is copied:
#   outside Git       the folder that holds flake.nix, whole
#   in a repository   everything Git tracks of the repository, wherever in it
#                     flake.nix lies, and the files of its submodules when the
#                     flake asks for them (inputs.self.submodules = true) or
#                     is named with ?submodules=1
#
# keep_out_of_flakes OPTION DIR PATTERN...: say why and return 2 when DIR
# would be copied. DIR need not exist yet. The patterns name the files below
# DIR that count when Git tracks them. Statuses are tested one by one, because
# the callers test the function's own status.
keep_out_of_flakes() {
  local option="$1" dir="$2"
  shift 2
  local -a chain=() trees=() reach=() names=() pathspecs=()
  local above="$dir" index inner top tree name flakes entry listed_as pattern more="" submodules=""
  while :; do
    chain+=("$above")
    if [[ "$above" == "/" ]]; then
      break
    fi
    above="${above%/*}"
    above="${above:-/}"
  done
  # From the root down. trees collects the folders that hold .git; until the
  # first of them, a flake.nix is one outside Git. A flake.nix that is a link
  # to nowhere is still one for Nix once the link is repaired.
  for ((index = ${#chain[@]} - 1; index >= 0; index--)); do
    above="${chain[index]}"
    if [[ -e "$above/.git" ]]; then
      trees+=("$above")
    fi
    if [[ ${#trees[@]} -eq 0 ]] && [[ -e "$above/flake.nix" || -L "$above/flake.nix" ]]; then
      echo "$option $dir is inside $above, which holds a flake.nix and is not in a Git repository." >&2
      echo "Nix copies such a folder whole into /nix/store whenever the flake is evaluated, and every account of this Mac can read /nix/store." >&2
      echo "Move it out of $above. If the flake was evaluated already, the copy stays in /nix/store until a garbage collection (nix store gc) removes it." >&2
      return 2
    fi
  done
  # Every repository above DIR that tracks a flake.nix is asked, not only the
  # nearest: it reaches DIR's files when it tracked them itself before a
  # repository was made further down, and when the repositories between it
  # and DIR are its submodules.
  for ((index = 0; index < ${#trees[@]}; index++)); do
    top="${trees[index]}"
    if ! answered "$top" -- ':(top,glob)**/flake.nix'; then
      echo "$option $dir is inside $top, which holds .git, but Git could not say which files it tracks there:" >&2
      echo "$answer" >&2
      echo "Nix copies what Git tracks of a repository with a flake.nix into /nix/store. Move $dir out of $top, or repair the repository." >&2
      return 2
    fi
    flakes="$answer"
    if [[ -z "$flakes" ]]; then
      continue
    fi
    # A submodule is an entry of mode 160000 under the folder's own name. Git
    # itself lists a submodule's files only when its settings name the
    # submodule; Nix reads .gitmodules and copies them without that. A folder
    # that holds .git and is no such entry is a repository of its own, which
    # the one above does not know. The way down goes on past it: a folder
    # further down can still be a submodule of the repository above.
    reach=("$top")
    for ((inner = index + 1; inner < ${#trees[@]}; inner++)); do
      below "${reach[-1]}" "${trees[inner]}"
      name="$below_name"
      # The first entry, read with -z: Git then writes a name as it is, and
      # not in quotes when it holds a quote, a backslash or a tab. The full
      # stop keeps a line break at the end of a name: $(...) drops those.
      entry="$(
        tracked "${reach[-1]}" --stage -z -- ":(top,icase,literal)$name" 2>/dev/null | {
          IFS= read -r -d '' entry || true
          printf '%s.' "$entry"
        }
      )" || true
      entry="${entry%.}"
      # The entry of the folder itself, not of a file below it: its name is
      # as long as the folder's.
      listed_as="${entry#*$'\t'}"
      if [[ "$entry" != "160000 "* || ${#listed_as} -ne ${#name} ]]; then
        continue
      fi
      reach+=("${trees[inner]}")
    done
    if [[ ${#reach[@]} -gt 1 || $((index + 1)) -lt ${#trees[@]} ]]; then
      submodules=" Files of a submodule are copied with it when the flake asks for them (inputs.self.submodules = true) or is named with ?submodules=1."
    fi
    for tree in "${reach[@]}"; do
      # DIR's name below that repository, its glob characters taken as they
      # are written.
      below "$tree" "$dir"
      name="$below_name"
      name="${name//\\/\\\\}"
      name="${name//\*/\\*}"
      name="${name//\?/\\?}"
      name="${name//\[/\\[}"
      pathspecs=()
      for pattern in "$@"; do
        pathspecs+=(":(top,glob,icase)${name:+$name/}$pattern")
      done
      if ! answered "$tree" --recurse-submodules -- "${pathspecs[@]}"; then
        echo "$option $dir is inside $tree, which holds .git, but Git could not say which files it tracks there:" >&2
        echo "$answer" >&2
        echo "Nix copies what Git tracks of a repository with a flake.nix into /nix/store, and $top has one (${flakes%%$'\n'*}). Move $dir out of $top, or repair the repository." >&2
        return 2
      fi
      if [[ -z "$answer" ]]; then
        continue
      fi
      lines_of "$answer"
      names=("${lines[@]}")
      if [[ ${#names[@]} -gt 3 ]]; then
        more=" and $((${#names[@]} - 3)) more"
      fi
      echo "$option $dir holds files that Git tracks ($(listed "${names[@]:0:3}")$more), and the repository $top has a flake.nix (${flakes%%$'\n'*})." >&2
      echo "Nix copies what Git tracks of such a repository into /nix/store whenever the flake is evaluated, and every account of this Mac can read /nix/store.$submodules" >&2
      echo "Stop tracking them (git rm --cached, and name the folder in .gitignore), or move the folder out of $top. If the flake was evaluated already, the copy stays in /nix/store until a garbage collection (nix store gc) removes it." >&2
      return 2
    done
  done
  return 0
}

# accept_place DIR: the questions about the place of the private store, which
# need not exist yet. Says why and returns the status to end with when the
# place is refused.
accept_place() {
  keep_out_of_flakes --private-store "$1" 'store/**' 'state/**' 'log/**' || return 2
  # Nix goes by its own records: it would list a stage as built although the
  # deletion has taken the stage's files, and train on what is left of it.
  if [[ -e "$1/.mww-train-deleting" || -L "$1/.mww-train-deleting" ]]; then
    echo "--private-store $1: this store is being deleted, or a deletion of it was interrupted. Stages that Nix lists as built there may have lost their files." >&2
    echo "Finish the deletion first (the same command with --delete-private-store in place of the training's options), then train again." >&2
    return 1
  fi
  return 0
}

# recordings OPTION DIR: check a folder of recordings and leave its resolved
# path in $recordings_dir.
recordings_dir=""
recordings() {
  if [[ ! -d "$2" ]]; then
    echo "$1 $2 is not a folder." >&2
    exit 2
  fi
  recordings_dir="$(resolve_dir "$2")"
  require_recordings "$1" "$recordings_dir"
  keep_out_of_flakes "$1" "$recordings_dir" '**/*.wav' || exit 2
}
# The stages take both names, and "" says that there are no such recordings.
personal=""
negative=""
if [[ -n "$personal_dir" ]]; then
  recordings --personal "$personal_dir"
  personal="$recordings_dir"
fi
if [[ -n "$negative_dir" ]]; then
  recordings --negative "$negative_dir"
  negative="$recordings_dir"
fi

# A dry run without a private store answers one question: can this training
# be assembled? Every stage is evaluated in a store that is thrown away when
# the program ends. Recordings are not read for that, so stand-ins take their
# place and nothing confidential is copied into that store, wherever the
# temporary folder is.
throwaway=""
remove_throwaway() {
  if [[ -n "$throwaway" && -d "$throwaway" ]]; then
    chmod -R u+w "$throwaway"
    rm -rf "$throwaway"
  fi
}
# stand_in NAME: a folder that holds one empty recording.
stand_in() {
  mkdir "$throwaway/$1"
  : > "$throwaway/$1/stand-in.wav"
  printf '%s' "$throwaway/$1"
}
if [[ -z "$private_store" ]]; then
  throwaway="$(mktemp -d "${TMPDIR:-/tmp}/mww-train-dry-run.XXXXXX")"
  trap remove_throwaway EXIT
  throwaway="$(resolve_dir "$throwaway")"
  private_store="$throwaway/private"
  mkdir "$private_store"
  if [[ -n "$personal" ]]; then
    personal="$(stand_in personalDir)"
  fi
  if [[ -n "$negative" ]]; then
    negative="$(stand_in negativeDir)"
  fi
else
  refuse_nix_volume "$private_store"
  if [[ -L "$private_store" && ! -e "$private_store" ]]; then
    echo "--private-store $private_store is a link to a folder that is not there or cannot be reached (a volume that is not mounted? a folder that cannot be entered?)." >&2
    exit 1
  fi
  if [[ -e "$private_store" && ! -d "$private_store" ]]; then
    echo "--private-store $private_store is not a folder." >&2
    exit 2
  fi
  # The place is asked about before anything is made or changed there, so
  # that a folder that is refused is left as it was found and no new folder
  # is left behind. Where the store is, or will be: the part of the name that
  # exists is resolved, and the rest is what mkdir -p adds to it.
  existing="$private_store"
  missing=()
  while [[ ! -e "$existing" ]]; do
    # A link that leads nowhere, or into a folder that cannot be entered,
    # does not say where the store would be, and the folder that holds the
    # link is not that place.
    if [[ -L "$existing" ]]; then
      echo "--private-store $private_store: $existing is a link to a folder that is not there or cannot be reached (a volume that is not mounted? a folder that cannot be entered?), so mww-train cannot tell where the store is." >&2
      exit 1
    fi
    missing=("${existing##*/}" "${missing[@]}")
    case "$existing" in
      */*) existing="${existing%/*}"; existing="${existing:-/}" ;;
      *) existing="."; break ;;
    esac
  done
  # The first folder that mkdir will add, for the case that it stops half way.
  first_new=""
  if [[ ${#missing[@]} -gt 0 ]]; then
    first_new="${existing%/}/${missing[0]}"
  fi
  # A folder that its owner cannot enter cannot say where it is, and its mode
  # is not changed before the place is accepted. Its name is read like one
  # that is still to be made: the folder above it, and the name below that.
  # Where the name does not say that much, the mode is the user's to set.
  # The mode is read as four digits, the set-id bits and the sticky bit first.
  found_mode=""
  if [[ ${#missing[@]} -eq 0 && ! -x "$existing" ]]; then
    if [[ -L "$existing" || "${existing##*/}" == ".." ]]; then
      if owner_is_let_in "$existing"; then
        echo "--private-store $private_store cannot be entered, although its mode allows it: something else keeps its owner out (an access list entry? ls -lde shows them). mww-train changes the mode only." >&2
      else
        echo "--private-store $private_store cannot be entered: its mode does not allow it. mww-train sets the mode of a folder that is named directly; this one is reached through a link, or as \"..\"." >&2
        echo "Set its mode yourself (chmod 700), then run the same command again." >&2
      fi
      exit 1
    fi
    found_mode="$(/usr/bin/stat -f '%Mp%03Lp' -- "$existing")"
    missing=("${existing##*/}")
    case "$existing" in
      */*) existing="${existing%/*}"; existing="${existing:-/}" ;;
      *) existing="." ;;
    esac
  fi
  # What is left of the name has to be entered to learn where it is. A folder
  # above the store that cannot be, or the folder the command is run in when
  # the store is named ".", is not mww-train's to open.
  if [[ -e "$existing" && ! -d "$existing" ]]; then
    echo "--private-store $private_store: $existing is not a folder." >&2
    exit 2
  fi
  if [[ ! -x "$existing" ]]; then
    if owner_is_let_in "$existing"; then
      echo "--private-store $private_store: the folder $existing cannot be entered, although its mode allows it: something else keeps its owner out (an access list entry? ls -lde shows them). So mww-train cannot tell where the store is." >&2
    else
      echo "--private-store $private_store: the folder $existing cannot be entered (its mode does not allow it), so mww-train cannot tell where the store is." >&2
      echo "Set its mode yourself (chmod 700 for the store's own folder), then run the same command again." >&2
    fi
    exit 1
  fi
  planned="$(resolve_dir "$existing")"
  for part in "${missing[@]}"; do
    case "$part" in
      ""|.) ;;
      ..) planned="${planned%/*}"; planned="${planned:-/}" ;;
      *) planned="${planned%/}/$part" ;;
    esac
  done
  # Said here, before the folder is made: afterwards it would be left behind.
  if [[ "$planned" == *$'\n' ]]; then
    echo "The folder $private_store cannot be used: its name is not read back as it is written (a line break at its end?)." >&2
    exit 1
  fi
  refuse_nix_volume "$planned"
  accept_place "$planned" || exit $?
  # A mode is written in five digits here: given fewer, the chmod of
  # coreutils leaves the set-id bits of a folder as they are.
  if ! (umask 077 && mkdir -p -- "$private_store"); then
    echo "--private-store $private_store could not be made; mkdir says why above." >&2
    if [[ -n "$first_new" && -d "$first_new" ]]; then
      echo "On the way to it $first_new was made, and is left in place." >&2
    fi
    exit 1
  fi
  chmod -- 00700 "$private_store"
  # The mode lets the owner in now. What still keeps them out is something
  # else, an access list entry for one, and is not mww-train's to change.
  if [[ ! -x "$private_store" ]]; then
    echo "--private-store $private_store cannot be entered, although its mode allows it now: something else keeps its owner out (an access list entry? ls -lde shows them). mww-train changes the mode only." >&2
    if [[ -n "$found_mode" ]]; then
      chmod -- "0$found_mode" "$private_store"
      echo "The folder has the mode it was found with again." >&2
    fi
    exit 1
  fi
  private_store="$(resolve_dir "$private_store")"
  if [[ ! "$private_store" -ef "$planned" ]]; then
    echo "--private-store: the folder that was made ($private_store) is not the one that was asked about ($planned). Something changed the folders above it meanwhile; nothing was built." >&2
    exit 1
  fi
  # A folder that could not be entered could not be looked into either: a
  # flake.nix or a repository of its own, the note of a deletion. Now it can,
  # so it is asked once more, and a folder that is refused gets back the mode
  # it was found with.
  if [[ -n "$found_mode" ]]; then
    refused=0
    accept_place "$private_store" || refused=$?
    if [[ "$refused" != "0" ]]; then
      chmod -- "0$found_mode" "$private_store"
      exit "$refused"
    fi
  fi
fi

stage_arguments=()
while IFS= read -r line || [[ -n "$line" ]]; do
  case "$line" in
    ?*=*) stage_arguments+=(--argstr "${line%%=*}" "${line#*=}") ;;
    *) echo "$stage_arguments_file: not a name=value line: $line" >&2; exit 2 ;;
  esac
done < "$stage_arguments_file"

# The stages' working folders hold what they derive from the recordings.
# build-dir (below) keeps them in the private store, and since Nix 2.32 a
# folder's name says which Nix process made it, which is how the ones an
# interrupted stage left behind are found. An older Nix would leave them
# there for good, or would only warn about the setting and use the system's
# temporary folder, so it is asked first.
nix_version="$(nix --version 2>/dev/null || true)"
nix_version="${nix_version%%$'\n'*}"
if [[ -z "$nix_version" ]]; then
  echo "mww-train needs nix on PATH (Nix 2.32 or later, with the nix command), and none answered." >&2
  exit 1
fi
if [[ "${nix_version##* }" =~ ^([0-9]+)\.([0-9]+) ]]; then
  if (( 10#${BASH_REMATCH[1]} < 2 || (10#${BASH_REMATCH[1]} == 2 && 10#${BASH_REMATCH[2]} < 32) )); then
    echo "mww-train needs Nix 2.32 or later; the nix on PATH is: $nix_version" >&2
    echo "An older Nix does not name a stage's working folder after its process, so what an interrupted stage derived from the recordings could not be cleaned up." >&2
    exit 1
  fi
else
  echo "Note: the nix on PATH does not give its version as a number ($nix_version). mww-train is written for Nix 2.32 or later." >&2
fi
if ! nix config show build-dir >/dev/null; then
  echo "mww-train needs a Nix with the nix command and the build-dir setting. The nix on PATH ($nix_version) did not answer for it." >&2
  exit 1
fi

# Nix removes a stage's working folder when the stage ends, also when the
# stage is killed. When Nix itself was killed, or the Mac went down, the
# folder stays with everything the stage had written. Its name carries the id
# of the Nix process that made it, so the ones whose process is gone are
# removed here. A build that is still running in this store keeps its folder.
#
# When only Nix was killed, its stage may still be running. It is stopped
# before its folder goes and before Nix builds the same stage again: two
# builds of one stage would write into the same output.
#
# clear_interrupted_builds [say]: with "say", for a dry run, only tell what a
# training would stop and remove.
clear_interrupted_builds() {
  local left owner
  for left in "$private_store"/state/builds/nix-*; do
    [[ -d "$left" && ! -L "$left" ]] || continue
    owner="${left##*/nix-}"
    owner="${owner%%-*}"
    if ! [[ "$owner" =~ ^[0-9]+$ ]]; then
      echo "Left in place, because its name does not say which Nix process made it: $left" >&2
      continue
    fi
    if nix_process "$owner"; then
      continue
    fi
    if [[ "${1:-}" == "say" ]]; then
      if run_from_inside "$left"; then
        echo "Run from this folder, a training would stop: the command is run from inside $left, the working folder an interrupted stage left behind."
        continue
      fi
      stage_left_in "$left"
      if [[ ${#stage_processes[@]} -gt 0 ]]; then
        echo "A training first stops the stage that an interrupted run left running (process $stage_named)."
      fi
      if [[ -n "$stage_unreached" ]]; then
        echo "A training would stop with an error at $left: process $stage_unreached works in a folder there that has been removed, or that cannot be read. Stop that process first."
        continue
      fi
      if [[ -n "$stage_others" ]]; then
        echo "A training does not stop what a program that is still running started there (process $stage_others)."
      fi
      if [[ -n "$stage_terminal" ]]; then
        echo "A training does not stop what has a terminal, or runs this command, there (process $stage_terminal)."
      fi
      echo "A training first removes the working folder an interrupted stage left behind: $left"
      continue
    fi
    stop_stage_left_in "$left" || exit 1
    # Asked to end, a stage can take its own folder away.
    if [[ ! -e "$left" && ! -L "$left" ]]; then
      echo "The working folder an interrupted stage left behind was gone before mww-train removed it: $left"
      continue
    fi
    chmod -R u+rwX "$left"
    rm -rf "$left"
    echo "Removed the working folder an interrupted stage left behind: $left"
  done
}

# The store's address is a URL. Nix splits it at "&" and decodes "%XX", so a
# folder name with such characters would open a store somewhere else, outside
# the folder that was just made private. Every byte that could mean something
# in a URL is therefore written as %XX.
url_path() {
  local LC_ALL=C text="$1" encoded="" character index
  for ((index = 0; index < ${#text}; index++)); do
    character="${text:index:1}"
    case "$character" in
      [A-Za-z0-9/._~-]) encoded+="$character" ;;
      *)
        printf -v character '%%%02X' "$(( $(printf '%d' "'$character") & 255 ))"
        encoded+="$character"
        ;;
    esac
  done
  printf '%s' "$encoded"
}
store_address="$(url_path "$private_store")"

# The private store is built on this Mac and nowhere else, and it keeps its
# finished stages, whatever nix.conf says:
#   builders ''               a remote builder would be sent the recordings and
#                             would keep them in its own /nix/store
#   substitute false          no binary cache holds these stages; do not ask
#   post-build-hook ''        nix.conf may name programs that Nix runs around
#   pre-build-hook ''         every build; the usual one uploads what was
#   run-diff-hook false       built to a cache
#   sync-before-registering   flush a finished stage to disk before Nix records
#                             it, so that a power cut does not leave a stage
#                             recorded as built with part of its files missing
#   build-dir                 the stages' working folders hold what they derive
#                             from the recordings; keep them in the private
#                             store
#   min-free 0                nix.conf may have Nix collect garbage when the
#                             disk runs low. No link leads to a stage of the
#                             private store, so that collection removes every
#                             finished stage, the ones this run continues from
#                             among them. It runs when Nix writes the first new
#                             file into the store, which is before any stage is
#                             built, and in a dry run too
build=(
  nix build --impure --no-link -L
  --option builders '' --option substitute false
  --option post-build-hook '' --option pre-build-hook '' --option run-diff-hook false
  --option sync-before-registering true
  --option build-dir "$private_store/state/builds"
  --option min-free 0
  --store "local?store=$store_address/store&state=$store_address/state&log=$store_address/log"
  -f "$private_stages" "$attribute"
  "${stage_arguments[@]}"
  --argstr personalDir "$personal" --argstr negativeDir "$negative"
)

if [[ "$dry_run" == "1" ]]; then
  "${build[@]}" --dry-run
  if [[ -n "$throwaway" ]]; then
    echo "Dry run without a private store: the training can be assembled. Nothing was built."
  else
    clear_interrupted_builds say
    echo "Dry run: nothing was built. A stage that Nix did not list is in the private store already."
  fi
  exit 0
fi

mkdir -p -- "$out_dir"
if [[ ! -w "$out_dir" ]]; then
  echo "--out $out_dir cannot be written to." >&2
  exit 2
fi

clear_interrupted_builds
package="$("${build[@]}" --print-out-paths)"

# The store's files are read-only. install replaces what an earlier run left
# and writes them with a mode the next run can replace.
install -m 644 -- "$package"/* "$out_dir"/
echo "Model files copied to $out_dir:"
ls -- "$out_dir"
# Files of the same name were replaced, and a model that was trained without
# the recordings looks the same from outside. So the last line says what
# went into this one.
trained_on="generated speech"
if [[ -n "$personal" ]]; then
  trained_on+=", the recordings in --personal $personal"
fi
if [[ -n "$negative" ]]; then
  trained_on+=", the recordings in --negative $negative"
fi
if [[ -z "$personal$negative" ]]; then
  trained_on+=" alone (no --personal, no --negative)"
fi
echo "The model was trained on $trained_on."
