#ifndef __SD_WEIGHTS_FILE_READ_QUEUE_H__
#define __SD_WEIGHTS_FILE_READ_QUEUE_H__

#include <functional>
#include <memory>
#include <thread>

namespace sd::weights {
    class FileReadQueue {
        struct Job;
        struct State;

    public:
        class Ticket {
        public:
            Ticket() = default;
            Ticket(Ticket&&) noexcept = default;
            Ticket& operator=(Ticket&& other) noexcept;
            ~Ticket();

            explicit operator bool() const { return job_ != nullptr; }
            bool pending() const;
            bool wait() const;
            // Cancel a queued read, or wait until an active read has let go of its buffers.
            void reset();

        private:
            friend class FileReadQueue;
            Ticket(std::shared_ptr<State> state, std::shared_ptr<Job> job);

            std::shared_ptr<State> state_;
            std::shared_ptr<Job> job_;
        };

        FileReadQueue();
        ~FileReadQueue();
        Ticket enqueue(std::function<bool()> read);

    private:
        static void run(State& state);

        std::shared_ptr<State> state_;
        std::thread worker_;
    };
}

#endif  // __SD_WEIGHTS_FILE_READ_QUEUE_H__
