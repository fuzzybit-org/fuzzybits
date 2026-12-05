# Runs known-bug test cases (label `bug`) for ctest:
#
#   cmake -DCASE=<test executable> -DFILTER=<Catch2 test spec> -P known_bug_case.cmake
#
# Their ctest entry sets WILL_FAIL, so it passes while the cases fail and fails once they pass. WILL_FAIL
# inverts a non-zero exit but not a crash, which CTest reports as an exception and fails whatever WILL_FAIL
# says, so this script turns every failure of the cases, a crash included, into an ordinary non-zero exit.
execute_process(COMMAND "${CASE}" "${FILTER}" RESULT_VARIABLE result)
if(result STREQUAL "0")
  message("${FILTER} passes: its bugs may be fixed. Move the cases out of the `bug` label (input/bugs/README.md).")
else()
  message(FATAL_ERROR "${FILTER} still fails, as its open issue expects: ${result}")
endif()
