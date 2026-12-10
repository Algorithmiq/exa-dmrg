# Catch2 3 for the C++ tests: an installed one (as in CI and the DevContainer),
# else the release archive pinned by its hash, which update-tools.yml moves. Built without the
# warnings and the sanitizers of the project. 3.4 for DISCOVERY_MODE, the version of Ubuntu 24.04.
include(FetchContent)
FetchContent_Declare(
  Catch2
  URL
    https://github.com/catchorg/Catch2/archive/refs/tags/v3.16.1.tar.gz
  URL_HASH
    SHA256=d16bd1b8b2364918bd472cb216394acb93bde6784890df0d91bccfb3f28d777d
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SYSTEM
  EXCLUDE_FROM_ALL
  FIND_PACKAGE_ARGS
    3.4
)
FetchContent_MakeAvailable(Catch2)
# an installed Catch2 puts its modules on the path itself
if(catch2_SOURCE_DIR)
  list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")
endif()
include(Catch)

# The tags of a test case that are its ctest label, for the presets that leave these labels out.
set(
  EXA_DMRG_CATCH_LABEL_TAGS
  long
  slow
  heavy
  tsan-race
)

# exa_dmrg_catch_tests(<target> PREFIX <prefix> [LABELS <label>...]
#                      [ENVIRONMENT <var>=<value>...] [PROPERTIES <property> <value>...])
#
# Registers a ctest test per test case of the Catch2 executable <target>, named
# <prefix><test case>. A case with one of the tags of EXA_DMRG_CATCH_LABEL_TAGS gets that label
# (one such tag per case: ctest stops when a case has two), every case the LABELS given, and a
# case that calls SKIP() is reported as skipped. The cases are listed when ctest runs, not at
# build time, so that the build never runs a test executable.
#
# The label tags are read from the sources of the target only: a tagged case in a header that a
# source includes gets no listing for its tag, and never runs.
#
# ENVIRONMENT sets the variables for every case. catch_discover_tests splits a property value at
# its semicolons, so PROPERTIES takes the properties of one value only. Catch2 3.8 has
# ADD_TAGS_AS_LABELS and sets SKIP_RETURN_CODE itself from 3.7.1, but Ubuntu ships 3.4 and 3.7.
function(exa_dmrg_catch_tests target)
  cmake_parse_arguments(
    PARSE_ARGV 1
    arg
    ""
    "PREFIX"
    "LABELS;ENVIRONMENT;PROPERTIES"
  )

  # the tags, read from the sources of the target
  get_target_property(sources ${target} SOURCES)
  get_target_property(source_dir ${target} SOURCE_DIR)
  set(source "")
  foreach(file IN LISTS sources)
    cmake_path(ABSOLUTE_PATH file BASE_DIRECTORY "${source_dir}")
    file(READ "${file}" text)
    string(APPEND source "${text}")
  endforeach()

  # One listing for the cases of each label tag that the sources have, one for the others. Each
  # listing is a list of test names, which the labels and the environment below need.
  set(untagged "")
  set(lists "")
  set(content "")
  foreach(tag IN LISTS EXA_DMRG_CATCH_LABEL_TAGS)
    string(APPEND untagged "~[${tag}]")
    string(
      FIND "${source}"
      "[${tag}]"
      at
    )
    if(at GREATER -1)
      set(list ${target}_${tag})
      catch_discover_tests(
        ${target}
        TEST_SPEC "[${tag}]"
        TEST_PREFIX "${arg_PREFIX}"
        TEST_LIST ${list}
        DISCOVERY_MODE PRE_TEST
        PROPERTIES
          SKIP_RETURN_CODE 4
          ${arg_PROPERTIES}
      )
      list(APPEND lists ${list})
      set(
        labels
        ${tag}
        ${arg_LABELS}
      )
      string(
        APPEND content
        "if(${list})\n"
        "  set_tests_properties(\${${list}} PROPERTIES LABELS [==[${labels}]==])\n"
        "endif()\n"
      )
    endif()
  endforeach()
  set(list ${target}_untagged)
  catch_discover_tests(
    ${target}
    TEST_SPEC "${untagged}"
    TEST_PREFIX "${arg_PREFIX}"
    TEST_LIST ${list}
    DISCOVERY_MODE PRE_TEST
    PROPERTIES
      SKIP_RETURN_CODE 4
      ${arg_PROPERTIES}
  )
  list(APPEND lists ${list})
  if(arg_LABELS)
    string(
      APPEND content
      "if(${list})\n"
      "  set_tests_properties(\${${list}} PROPERTIES LABELS [==[${arg_LABELS}]==])\n"
      "endif()\n"
    )
  endif()
  if(arg_ENVIRONMENT)
    foreach(list IN LISTS lists)
      string(
        APPEND content
        "if(${list})\n"
        "  set_tests_properties(\${${list}} PROPERTIES ENVIRONMENT [==[${arg_ENVIRONMENT}]==])\n"
        "endif()\n"
      )
    endforeach()
  endif()

  # a case with two label tags would be in two listings, as two tests of the same name
  list(LENGTH lists n_lists)
  if(n_lists GREATER 2)
    list(REMOVE_ITEM lists ${target}_untagged)
    list(JOIN EXA_DMRG_CATCH_LABEL_TAGS ", " tags)
    # list(FIND), not IN_LIST: ctest reads this file without the policies of the project
    string(
      APPEND content
      "set(names \"\")\n"
      "foreach(list IN ITEMS ${lists})\n"
      "  foreach(name IN LISTS \${list})\n"
      "    list(FIND names \"\${name}\" at)\n"
      "    if(at GREATER -1)\n"
      "      message(FATAL_ERROR \"${target}: the test case \${name} has two of the tags ${tags}\")\n"
      "    endif()\n"
      "    list(APPEND names \"\${name}\")\n"
      "  endforeach()\n"
      "endforeach()\n"
    )
  endif()

  # ctest includes this file after the listings, which define the lists of names
  if(content)
    set(
      properties_file
      "${CMAKE_CURRENT_BINARY_DIR}/${target}_properties.cmake"
    )
    file(WRITE "${properties_file}" "${content}")
    set_property(
      DIRECTORY
      APPEND
      PROPERTY
        TEST_INCLUDE_FILES
          "${properties_file}"
    )
  endif()
endfunction()
