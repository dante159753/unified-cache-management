# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

pybind11_add_module(ucmhasher cpy/hasher.py.cc)
set_target_properties(ucmhasher PROPERTIES INSTALL_RPATH "$ORIGIN")

file(RELATIVE_PATH INSTALL_REL_PATH
     ${UCM_ROOT_DIR}
     ${CMAKE_CURRENT_SOURCE_DIR}
)
install(TARGETS ucmhasher LIBRARY DESTINATION ${INSTALL_REL_PATH} COMPONENT ucm)
