execute_process(
    COMMAND "${MNIST_EXECUTABLE}" "${MNIST_FIXTURE_DIR}" 4
    RESULT_VARIABLE status
    OUTPUT_VARIABLE output
    ERROR_VARIABLE errors
)
if(NOT status STREQUAL "0")
    message(FATAL_ERROR "Пример MNIST завершился с кодом ${status}\n${output}${errors}")
endif()

if(NOT output MATCHES "обучение 65 примеров, тест 67 примеров" OR
   NOT output MATCHES "Эпоха 4/4, train loss [0-9]+\\.[0-9]+")
    message(FATAL_ERROR "Ожидалось четыре эпохи на отдельной обучающей выборке\n${output}")
endif()

if(NOT output MATCHES "loss ([0-9]+\\.[0-9]+), accuracy 98\\.5075% \\(66/67\\)")
    message(FATAL_ERROR "Ожидалось 66 правильных ответов из 67 тестовых примеров\n${output}")
endif()
if(NOT (CMAKE_MATCH_1 GREATER 0 AND CMAKE_MATCH_1 LESS 0.5))
    message(FATAL_ERROR "Потери должны быть усреднены по всей тестовой выборке\n${output}")
endif()
