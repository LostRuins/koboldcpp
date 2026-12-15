#!/bin/sh
# Generates a C++ header embedding the given .dgl templates as raw strings.
#
# Usage: api_templates_gen.sh <output_path> <template.dgl>...
#
# The header defines `sd::api::templates::sources`, a map of template name
# (the .dgl file stem) to the raw template source, as consumed by
# `render_template()` in src/api/generation_template.cpp. The output matches
# the header upstream stable-diffusion.cpp generates with CMake at configure
# time (see SD_API_TEMPLATE_CONTENT in the upstream CMakeLists.txt); the
# KoboldCpp Makefile has no CMake step, so it generates the header directly
# from the vendored .dgl sources via this script.

set -eu

if [ $# -lt 2 ]; then
    echo "usage: $0 <output_path> <template.dgl>..." >&2
    exit 1
fi

out_path=$1
shift

# Fail loudly on unreadable templates: a failing `cat` inside the redirect
# block below would otherwise leave a silently truncated header behind.
for file in "$@"; do
    if [ ! -r "$file" ]; then
        echo "$0: cannot read template '$file'" >&2
        exit 1
    fi
done

tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT

{
    printf '#ifndef __SD_API_TEMPLATES_H__\n'
    printf '#define __SD_API_TEMPLATES_H__\n'
    printf '#include <map>\n'
    printf '#include <string>\n'
    printf '#include <string_view>\n'
    printf 'namespace sd::api::templates {\n'
    printf 'inline const std::map<std::string, std::string_view> sources = {\n'
    for file in "$@"; do
        stem=${file##*/}
        printf '{"%s", R"SD_DGL(' "${stem%.dgl}"
        cat "$file"
        printf ')SD_DGL"},\n'
    done
    printf '};\n'
    printf '}\n'
    printf '#endif\n'
} > "$tmp"
cat "$tmp" > "$out_path"
