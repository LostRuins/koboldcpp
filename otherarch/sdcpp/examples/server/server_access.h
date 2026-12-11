#pragma once

#include "httplib.h"

struct SDSvrParams;

class SDHttpServer final : public httplib::Server {
public:
    explicit SDHttpServer(const SDSvrParams& params);

    // For handlers that reject a request before reading its body.
    static void close_after_response() { close_after_response_ = true; }

private:
    bool process_and_close_socket(socket_t socket) override;

    static thread_local bool close_after_response_;
};
