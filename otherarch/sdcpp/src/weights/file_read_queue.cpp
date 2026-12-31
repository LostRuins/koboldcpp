#include "weights/file_read_queue.h"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <list>
#include <mutex>
#include <utility>

namespace sd::weights {
    struct FileReadQueue::Job {
        enum class Status { Queued, Running, Finished };

        std::function<bool()> read;
        Priority priority;
        Status status = Status::Queued;
        bool result   = false;
        std::exception_ptr error;
    };

    struct FileReadQueue::State {
        std::mutex mutex;
        std::condition_variable ready;
        std::list<std::shared_ptr<Job>> queued;
        bool stopping = false;
    };

    FileReadQueue::Ticket::Ticket(std::shared_ptr<State> state, std::shared_ptr<Job> job)
        : state_(std::move(state)), job_(std::move(job)) {}

    FileReadQueue::Ticket& FileReadQueue::Ticket::operator=(Ticket&& other) noexcept {
        if (this != &other) {
            reset();
            state_ = std::move(other.state_);
            job_   = std::move(other.job_);
        }
        return *this;
    }

    FileReadQueue::Ticket::~Ticket() { reset(); }

    bool FileReadQueue::Ticket::pending() const {
        if (!job_)
            return false;
        std::lock_guard<std::mutex> lock(state_->mutex);
        return job_->status != Job::Status::Finished;
    }

    bool FileReadQueue::Ticket::queued() const {
        if (!job_)
            return false;
        std::lock_guard<std::mutex> lock(state_->mutex);
        return job_->status == Job::Status::Queued;
    }

    bool FileReadQueue::Ticket::wait() const {
        if (!job_)
            return false;
        std::unique_lock<std::mutex> lock(state_->mutex);
        state_->ready.wait(lock, [&] { return job_->status == Job::Status::Finished; });
        if (job_->error)
            std::rethrow_exception(job_->error);
        return job_->result;
    }

    bool FileReadQueue::Ticket::reset(bool wait) {
        if (!job_)
            return true;
        std::function<bool()> cancelled;
        {
            std::unique_lock<std::mutex> lock(state_->mutex);
            if (job_->status == Job::Status::Queued) {
                auto it = std::find(state_->queued.begin(), state_->queued.end(), job_);
                cancelled = std::move(job_->read);
                job_->status = Job::Status::Finished;
                state_->queued.erase(it);
            } else if (job_->status == Job::Status::Running) {
                if (!wait)
                    return false;
                state_->ready.wait(lock, [&] { return job_->status == Job::Status::Finished; });
            }
        }
        job_.reset();
        state_.reset();
        return true;
    }

    FileReadQueue::FileReadQueue() : state_(std::make_shared<State>()) {}

    FileReadQueue::~FileReadQueue() {
        std::list<std::shared_ptr<Job>> cancelled;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            state_->stopping = true;
            cancelled.swap(state_->queued);
            for (auto& job : cancelled)
                job->status = Job::Status::Finished;
        }
        for (auto& job : cancelled)
            job->read = {};
        state_->ready.notify_all();
        if (worker_.joinable())
            worker_.join();
    }

    FileReadQueue::Ticket FileReadQueue::enqueue(std::function<bool()> read, Priority priority) {
        auto job      = std::make_shared<Job>();
        job->read     = std::move(read);
        job->priority = priority;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            if (!worker_.joinable())
                worker_ = std::thread(&FileReadQueue::run, std::ref(*state_));
            auto position = state_->queued.end();
            if (priority == Priority::Segment)
                position = std::find_if(state_->queued.begin(), position, [](const auto& item) { return item->priority == Priority::Model; });
            state_->queued.insert(position, job);
        }
        state_->ready.notify_all();
        return Ticket(state_, std::move(job));
    }

    void FileReadQueue::run(State& state) {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lock(state.mutex);
                state.ready.wait(lock, [&] { return state.stopping || !state.queued.empty(); });
                if (state.stopping)
                    return;
                job = std::move(state.queued.front());
                state.queued.pop_front();
                job->status = Job::Status::Running;
            }
            try {
                job->result = job->read();
            } catch (...) {
                job->error = std::current_exception();
            }
            job->read = {};
            {
                std::lock_guard<std::mutex> lock(state.mutex);
                job->status = Job::Status::Finished;
            }
            state.ready.notify_all();
        }
    }
}
